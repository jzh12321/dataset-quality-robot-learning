#!/usr/bin/env python3
"""Stage 06 -- execute a trained policy on a MuJoCo Franka and save trajectories.

    python scripts/06_rollout_policy.py --run results/policies/<run_id>
    python scripts/06_rollout_policy.py --run <run_id> --mode closed_loop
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
    closed_loop     The policy sees observations rebuilt from the simulator via
                    `FrankaEEFEnv.hydra_observation()`, so errors compound as
                    they would on hardware. Possible because every field HYDRA
                    records is proprioceptive.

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

RECORD_KEYS = ("tcp_position", "tcp_rotvec", "arm_qpos", "ik_residual",
               "tracking_error", "joint_limit_margin", "gripper_width")


def _collect(records: list[dict]) -> dict:
    out = {k: np.array([r[k] for r in records], dtype=np.float32) for k in RECORD_KEYS}
    out["joint_limit_violated"] = np.array(
        [r["joint_limit_violated"] for r in records], dtype=bool
    )
    out["unstable"] = np.array([r["unstable"] for r in records], dtype=bool)
    return out


def replay_demo(env: FrankaEEFEnv, states: np.ndarray, actions: np.ndarray) -> dict:
    """Ground truth: drive the arm to each recorded absolute pose."""
    env.reset()
    records = []
    for state, action in zip(states, actions):
        records.append(
            env.step_pose_absolute(
                hydra_schema.state_position(state),
                hydra_schema.state_rotation(state),
                gripper=action[hydra_schema.GRIPPER_ACTION_DIM],
            )
        )
    return _collect(records)


def rollout(env, policy, states, *, closed_loop: bool, n_steps: int,
            viewer=None, vision_data=None, episode_id=None) -> dict:
    """Execute the policy's predicted delta poses."""
    if viewer is None:
        env.reset()
    else:
        with viewer.lock():
            env.reset()
    records, predictions = [], []
    for step in range(n_steps):
        observation = (
            env.hydra_observation()
            if closed_loop
            else hydra_schema.policy_observation(states[step])
        )
        if vision_data is not None:
            if closed_loop:
                raise ValueError(
                    "Visual closed-loop rollout needs rendered cameras in a scene "
                    "containing the task objects. Use teacher_forced for now."
                )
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
            if not viewer.is_running():
                break
            viewer.sync()
            time.sleep(1.0 / env.control_hz)
            if records[-1]["unstable"]:
                break
            continue
        records.append(record)
        if records[-1]["unstable"]:
            break
    out = _collect(records)
    out["predictions"] = np.array(predictions, dtype=np.float32)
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
    parser.add_argument("--no-gravity-compensation", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    policy, metadata = load_checkpoint(args.run / "policy.pt")
    source = args.source or metadata["source"]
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
    if metadata.get("config", {}).get("model_type", "mlp") == "vision":
        if args.mode == "closed_loop":
            raise SystemExit(
                "Visual closed-loop rollout is not available yet: the MuJoCo scene "
                "needs rendered camera views and the task objects."
            )
        episode_data = loader.load_episodes(frames, episode_ids)
        image_size = metadata.get("config", {}).get("image_size", [96, 128])
        vision_data = HydraVisionDataset(source, episode_data, image_size=image_size)
    env = FrankaEEFEnv(
        model_path=args.model_path,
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
        n = min(len(states), len(actions), args.max_steps) - 1
        if n <= 0:
            raise ValueError(f"Episode {episode_id} has no usable transitions")
        states, actions = states[:n], actions[:n]

        reference = replay_demo(env, states, actions)
        if args.visualize:
            import mujoco.viewer

            viewer_context = mujoco.viewer.launch_passive(env.model, env.data)
        result = rollout(env, policy, states, closed_loop=args.mode == "closed_loop",
                         n_steps=n, viewer=viewer_context, vision_data=vision_data,
                         episode_id=int(episode_id))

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
            "demo_replay_ik_residual": float(reference["ik_residual"].mean()),
            "policy_ik_residual_mean": float(result["ik_residual"].mean()),
            "policy_limit_violation_rate": float(result["joint_limit_violated"].mean()),
            "policy_unstable": bool(result["unstable"].any()),
        }
        summaries.append(summary)
        print(f"  ep {int(episode_id):3d}: {steps:4d} steps | "
              f"mean dev {summary['eef_deviation_mean_m']*1000:8.2f} mm | "
              f"final {summary['eef_deviation_final_m']*1000:8.2f} mm | "
              f"demo_ik {summary['demo_replay_ik_residual']:.4f} | "
              f"limit {summary['policy_limit_violation_rate']:.2f}")

    if viewer_context is not None:
        viewer_context.close()
    if vision_data is not None:
        vision_data.close()

    out_metadata = {
        "run_id": metadata["run_id"],
        "subset_name": metadata["subset_name"],
        "policy_run_dir": str(args.run),
        "rolled_out_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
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


if __name__ == "__main__":
    main()
