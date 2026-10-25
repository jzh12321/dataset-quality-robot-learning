#!/usr/bin/env python3
"""Stage 06 -- execute a trained policy on a MuJoCo Franka and save trajectories.

    python scripts/06_rollout_policy.py --run results/policies/<run_id>
    python scripts/06_rollout_policy.py --run <run_id> --mode closed_loop \
        --allow-virtual-camera-proxy --coffee-proxy-scene
    python scripts/06_rollout_policy.py --run <run_id> --visualize --episode-id 469

Scoring is stage 07; this saves raw trajectories only.

Reference trajectory
    The demo's **absolute** EEF poses from `observation.state`, replayed through
    the same IK. Not the demo's actions -- those are commands the real arm only
    tracked at 39-61% per axis, so integrating them drifts 0.39 m over an
    episode. Replaying the states is exact: measured median error 0.000 mm.

Modes
    teacher_forced  The policy sees the demo's observations; its predicted
                    delta poses are executed. Open loop, so it does not show
                    compounding error, but it isolates per-step accuracy.
    closed_loop     State inputs come from MuJoCo, and visual policies receive
                    virtual overview and end-effector-tracking renders. These
                    are a wiring smoke test, not calibrated HYDRA cameras or a
                    task-success evaluation.

Writes results/rollouts/<run_id>/: rollout_ep<NNN>.npz per episode (git-ignored)
and rollout_metadata.json (tracked).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import hydra_loader as loader
from src.data import hydra_schema
from src.data.vision_dataset import HydraVisionDataset
from src.policies.mlp_bc import load_checkpoint
from src.rollout.mujoco_franka import FrankaEEFEnv
from src.rollout.coffee_proxy_scene import build_coffee_proxy_scene

RECORD_KEYS = ("tcp_position", "tcp_rotvec", "arm_qpos", "ik_residual",
               "tracking_error", "joint_limit_margin", "gripper_width")


def _collect(records: list[dict]) -> dict:
    out = {k: np.array([r[k] for r in records], dtype=np.float32) for k in RECORD_KEYS}
    out["joint_limit_violated"] = np.array(
        [r["joint_limit_violated"] for r in records], dtype=bool
    )
    out["unstable"] = np.array([r["unstable"] for r in records], dtype=bool)
    return out


def _save_rgb(path: Path, image) -> None:
    """Write an RGB HWC or CHW image as PNG for visual-input inspection."""
    import cv2

    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8, copy=False)
    image = cv2.resize(image, (image.shape[1] * 4, image.shape[0] * 4),
                       interpolation=cv2.INTER_NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def replay_demo(env: FrankaEEFEnv, states: np.ndarray, actions: np.ndarray) -> dict:
    """Ground truth: drive the arm to each recorded absolute pose."""
    initial_ik_residual = env.reset_to_hydra_state(states[0])
    records = []
    for state, action in zip(states[1:], actions):
        records.append(
            env.step_pose_absolute(
                hydra_schema.state_position(state),
                hydra_schema.state_rotation(state),
                gripper=action[hydra_schema.GRIPPER_ACTION_DIM],
            )
        )
    out = _collect(records)
    out["initialization_ik_residual"] = float(initial_ik_residual)
    return out


def rollout(env, policy, states, *, closed_loop: bool, n_steps: int,
            viewer=None, vision_data=None, episode_id=None,
            vision_image_size=(64, 80), vision_policy=False,
            debug_image_dir=None, demo_images=None) -> dict:
    """Execute the policy's predicted delta poses."""
    if viewer is None:
        initialization_ik_residual = env.reset_to_hydra_state(states[0])
    else:
        with viewer.lock():
            initialization_ik_residual = env.reset_to_hydra_state(states[0])
    records, predictions = [], []
    for step in range(n_steps):
        observation = (
            env.hydra_observation()
            if closed_loop
            else hydra_schema.policy_observation(states[step])
        )
        if vision_policy:
            if closed_loop:
                main_image, wrist_image = env.render_vision_views(vision_image_size)
                if debug_image_dir is not None and step == 0:
                    stem = f"episode-{episode_id:03d}"
                    _save_rgb(Path(debug_image_dir) / f"{stem}-sim-main.png", main_image)
                    _save_rgb(Path(debug_image_dir) / f"{stem}-sim-wrist.png", wrist_image)
                    if demo_images is not None:
                        _save_rgb(Path(debug_image_dir) / f"{stem}-demo-main.png", demo_images[0])
                        _save_rgb(Path(debug_image_dir) / f"{stem}-demo-wrist.png", demo_images[1])
            else:
                if vision_data is None:
                    raise ValueError("teacher-forced vision rollout requires recorded images")
                main_image, wrist_image = vision_data.get_images(episode_id, step)
            prediction = policy.predict(main_image, wrist_image, observation)
        else:
            prediction = policy.predict(observation)
        delta_position, relative_rotation, gripper = hydra_schema.decode_target(prediction)
        predictions.append(prediction)
        if viewer is None:
            record = env.step_pose_delta(delta_position, relative_rotation, gripper)
        else:
            with viewer.lock():
                record = env.step_pose_delta(delta_position, relative_rotation, gripper)
            records.append(record)
            env.step_proxy_coffee_task(1.0 / env.control_hz)
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(1.0 / env.control_hz)
            if records[-1]["unstable"]:
                break
            continue
        records.append(record)
        env.step_proxy_coffee_task(1.0 / env.control_hz)
        if records[-1]["unstable"]:
            break
    out = _collect(records)
    out["predictions"] = np.array(predictions, dtype=np.float32)
    out["initialization_ik_residual"] = float(initialization_ik_residual)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="results/policies/<run_id>")
    parser.add_argument("--source", default=None)
    parser.add_argument("--out", type=Path, default=Path("results/rollouts"))
    parser.add_argument("--mode", choices=("teacher_forced", "closed_loop"),
                        default="teacher_forced")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--episode-id", type=int, default=None,
                        help="roll out this specific episode (must be in the run's subset)")
    parser.add_argument("--visualize", action="store_true",
                        help="show one policy episode live in the MuJoCo viewer")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--coffee-proxy-scene", action="store_true",
                        help="add an uncalibrated table/machine/cup proxy to the Panda MJCF")
    parser.add_argument("--save-visual-debug-images", action="store_true",
                        help="save first recorded and simulated camera views for comparison")
    parser.add_argument("--no-gravity-compensation", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-virtual-camera-proxy", action="store_true",
                        help="allow vision closed-loop smoke tests with uncalibrated virtual views")
    args = parser.parse_args()

    policy, metadata = load_checkpoint(args.run / "policy.pt")
    source = args.source or metadata["source"]
    is_vision = metadata.get("config", {}).get("model_type", "mlp") == "vision"
    if args.save_visual_debug_images and (not is_vision or args.mode != "closed_loop"):
        parser.error("--save-visual-debug-images requires a vision policy in closed_loop mode")
    print(f"run {metadata['run_id']} | subset {metadata['subset_name']} | mode {args.mode}")

    candidates = metadata.get("val_episode_ids") or metadata["episode_ids"]
    if not metadata.get("val_episode_ids"):
        print("  ! no held-out episodes; rolling out on TRAINING episodes")
    if args.episode_id is not None:
        if args.episode_id not in candidates:
            raise SystemExit(
                f"episode {args.episode_id} is not among this run's rollout episodes: {candidates}"
            )
        episode_ids = [args.episode_id]
    elif args.visualize:
        episode_ids = candidates[:1]
    else:
        episode_ids = candidates[: args.episodes]

    frames = loader.load_frames(source)
    vision_data = None
    debug_vision_data = None
    if metadata.get("config", {}).get("model_type", "mlp") == "vision":
        if args.mode == "closed_loop":
            if not args.allow_virtual_camera_proxy:
                raise SystemExit(
                    "Vision closed-loop uses uncalibrated virtual views. Re-run with "
                    "--allow-virtual-camera-proxy "
                    "for a wiring smoke test; do not interpret it as task performance."
                )
            print("  WARNING: virtual MuJoCo views and approximate scene; no HYDRA "
                  "camera calibration. This is a wiring smoke test only.", flush=True)
            if args.save_visual_debug_images:
                episode_data = loader.load_episodes(frames, episode_ids)
                debug_vision_data = HydraVisionDataset(
                    source, episode_data,
                    image_size=metadata.get("config", {}).get("image_size", [64, 80]),
                )
        else:
            episode_data = loader.load_episodes(frames, episode_ids)
            image_size = metadata.get("config", {}).get("image_size", [96, 128])
            vision_data = HydraVisionDataset(source, episode_data, image_size=image_size)
    model_path = args.model_path
    if args.coffee_proxy_scene:
        if not model_path:
            parser.error("--coffee-proxy-scene requires an explicit --model-path")
        model_path = str(build_coffee_proxy_scene(model_path))
        print(f"  proxy task scene: {model_path}", flush=True)
    env = FrankaEEFEnv(
        model_path=model_path,
        gravity_compensation=not args.no_gravity_compensation,
        seed=args.seed,
    )
    print(f"  env: {Path(env.model_path).name} | {env.n_substeps} substeps/step "
          f"| gravcomp={env.gravity_compensation}")

    run_dir = args.out / metadata["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    viewer_context = None
    for episode_id in episode_ids:
        episode = loader.episode_arrays(frames, episode_id)
        states, actions = episode["state"], episode["action"]
        # The policy target for row t uses state[t + 1], so the final row has
        # no next-state target and is not a valid rollout input.
        n = min(len(states) - 1, len(actions), args.max_steps)
        if n <= 0:
            raise ValueError(f"Episode {episode_id} has no usable transitions")
        states = states[:n + 1]
        actions = actions[:n]
        policy_states = states[:-1]
        demo_images = (
            debug_vision_data.get_images(int(episode_id), 0)
            if debug_vision_data is not None else None
        )

        reference = replay_demo(env, states, actions)
        if args.visualize:
            import mujoco.viewer

            viewer_context = mujoco.viewer.launch_passive(env.model, env.data)
        result = rollout(env, policy, policy_states, closed_loop=args.mode == "closed_loop",
                         n_steps=n, viewer=viewer_context, vision_data=vision_data,
                         episode_id=int(episode_id), vision_policy=is_vision,
                         vision_image_size=metadata.get("config", {}).get("image_size", [64, 80]),
                         debug_image_dir=(Path("results/figures/visual_proxy_debug") / metadata["run_id"]
                                          if args.save_visual_debug_images else None),
                         demo_images=demo_images)

        steps = min(len(result["tcp_position"]), len(reference["tcp_position"]))
        deviation = np.linalg.norm(
            result["tcp_position"][:steps] - reference["tcp_position"][:steps], axis=1
        )

        arrays = {f"demo_{k}": v for k, v in reference.items()}
        arrays.update({f"policy_{k}": v for k, v in result.items()})
        arrays["demo_states"] = states
        arrays["demo_actions"] = actions
        arrays["eef_deviation"] = deviation.astype(np.float32)
        np.savez_compressed(run_dir / f"rollout_ep{int(episode_id):03d}.npz", **arrays)

        summary = {
            "episode_id": int(episode_id),
            "steps": int(steps),
            "eef_deviation_mean_m": float(deviation.mean()),
            "eef_deviation_final_m": float(deviation[-1]) if steps else float("nan"),
            "eef_deviation_max_m": float(deviation.max()) if steps else float("nan"),
            "demo_initialization_ik_residual": reference["initialization_ik_residual"],
            "policy_initialization_ik_residual": result["initialization_ik_residual"],
            "demo_replay_ik_residual": float(reference["ik_residual"].mean()),
            "policy_ik_residual_mean": float(result["ik_residual"].mean()),
            "policy_limit_violation_rate": float(result["joint_limit_violated"].mean()),
            "policy_unstable": bool(result["unstable"].any()),
        }
        proxy_status = env.step_proxy_coffee_task(0.0)
        if args.coffee_proxy_scene and proxy_status is not None:
            summary["proxy_cup"] = proxy_status
        summaries.append(summary)
        print(f"  ep {int(episode_id):3d}: {steps:4d} steps | "
              f"mean dev {summary['eef_deviation_mean_m']*1000:8.2f} mm | "
              f"final {summary['eef_deviation_final_m']*1000:8.2f} mm | "
              f"demo_ik {summary['demo_replay_ik_residual']:.4f} | "
              f"limit {summary['policy_limit_violation_rate']:.2f}")
        if "proxy_cup" in summary:
            print(f"       cup-goal {proxy_status['goal_distance_xy_m']:.3f} m | "
                  f"button={proxy_status['button_pressed']} | "
                  f"brew={proxy_status['brew_elapsed_s']:.1f}s | "
                  f"proxy success={proxy_status['task_success']}")

    if viewer_context is not None:
        viewer_context.close()
    if vision_data is not None:
        vision_data.close()
    if debug_vision_data is not None:
        debug_vision_data.close()

    if is_vision and args.mode == "closed_loop":
        visual_observation = (
            "MuJoCo overview plus wrist-mounted proxy view; uncalibrated"
            if args.coffee_proxy_scene else
            "MuJoCo overview plus hand-tracking view; uncalibrated"
        )
    elif is_vision:
        visual_observation = "recorded HYDRA images"
    else:
        visual_observation = "proprioceptive state"

    out_metadata = {
        "run_id": metadata["run_id"],
        "subset_name": metadata["subset_name"],
        "policy_run_dir": str(args.run),
        "rolled_out_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "visual_observation": visual_observation,
        "scene_type": "uncalibrated_coffee_geometry_proxy" if args.coffee_proxy_scene
        else "provided_robot_mjcf",
        "proxy_task_definition": (
            "cup settled in goal marker, TCP touches button within 5 cm, then "
            "cup remains in goal region for 3 simulated seconds"
            if args.coffee_proxy_scene else None
        ),
        "visual_debug_images": (
            str(Path("results/figures/visual_proxy_debug") / metadata["run_id"])
            if args.save_visual_debug_images else None
        ),
        "reference": "demo absolute EEF poses from observation.state",
        "gravity_compensation": env.gravity_compensation,
        "mjcf": str(env.model_path),
        "control_hz": env.control_hz,
        "substeps": env.n_substeps,
        "seed": args.seed,
        "episodes": summaries,
        "aggregate": {
            "eef_deviation_mean_m": float(
                np.mean([s["eef_deviation_mean_m"] for s in summaries])
            ),
            "limit_violation_rate": float(
                np.mean([s["policy_limit_violation_rate"] for s in summaries])
            ),
            "any_unstable": bool(any(s["policy_unstable"] for s in summaries)),
        },
    }
    (run_dir / "rollout_metadata.json").write_text(json.dumps(out_metadata, indent=2) + "\n")
    print(f"\nSaved rollouts -> {run_dir}")
    print(f"  mean EEF deviation: "
          f"{out_metadata['aggregate']['eef_deviation_mean_m']*1000:.2f} mm")
    env.close()


if __name__ == "__main__":
    main()
