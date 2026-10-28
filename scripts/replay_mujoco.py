#!/usr/bin/env python3
"""Watch a HYDRA episode -- and optionally a trained policy -- on the MuJoCo Franka.

    # the recorded demo, as a video
    python scripts/replay_mujoco.py --episode 0 --video

    # demo and policy side by side
    python scripts/replay_mujoco.py --episode 115 --run results/policies/<run_id> --video

    # interactive window (macOS needs `mjpython scripts/replay_mujoco.py ... --viewer`)
    python scripts/replay_mujoco.py --episode 0 --viewer

The demo is replayed from `observation.state`, i.e. the recorded **absolute**
EEF poses, driven through the same IK the rollout uses. Not from the recorded
actions -- those are commands the real arm tracked at only 39-61% per axis, so
integrating them drifts ~0.39 m over an episode.

Replay is kinematic: IK solves each pose and the arm is placed there, with no
physics step. That is what you want for *looking* at the data (tracking error
~0.000 mm). `scripts/06_rollout_policy.py` steps physics instead, because there
the point is to measure what the controller actually achieves.

Writes to results/figures/replays/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco

from src.data import hydra_loader as loader
from src.data import hydra_schema
from src.rollout.mujoco_franka import FrankaEEFEnv, rotation_matrix_to_rotvec

TRACE_RGBA = {"demo": (0.2, 0.6, 1.0, 1.0), "policy": (1.0, 0.4, 0.2, 1.0)}


def demo_qpos(env: FrankaEEFEnv, states: np.ndarray):
    """Kinematic IK replay of the recorded absolute poses."""
    env.reset()
    poses, widths, errors = [], [], []
    for state in states:
        rotvec = rotation_matrix_to_rotvec(hydra_schema.state_rotation(state))
        env._ik_step(hydra_schema.state_position(state), rotvec)
        poses.append(env.arm_qpos.copy())
        widths.append(hydra_schema.state_gripper_width(state))
        errors.append(np.linalg.norm(env.tcp_pose()[0] - hydra_schema.state_position(state)))
    return np.array(poses), np.array(widths), np.array(errors)


def policy_qpos(env: FrankaEEFEnv, policy, states: np.ndarray, closed_loop: bool):
    """Step the policy the same way stage 06 does, keeping the arm configurations."""
    env.reset()
    poses, widths = [], []
    for step in range(len(states)):
        observation = (
            env.hydra_observation() if closed_loop
            else hydra_schema.policy_observation(states[step])
        )
        delta, relative, gripper = hydra_schema.decode_target(policy.predict(observation))
        info = env.step_pose_delta(delta, relative, gripper)
        poses.append(info["arm_qpos"].copy())
        widths.append(info["gripper_width"])
        if info["unstable"]:
            break
    return np.array(poses), np.array(widths)


def set_pose(env: FrankaEEFEnv, qpos, width):
    env.data.qpos[env.arm_qpos_adr] = qpos
    if env.model.nq >= 9:
        env.data.qpos[7] = env.data.qpos[8] = float(np.clip(width / 2, 0, 0.04))
    mujoco.mj_forward(env.model, env.data)


def add_trace(scene, points, rgba, width=0.0022):
    """Draw the TCP path as connected capsules in the render scene."""
    for a, b in zip(points[:-1], points[1:]):
        if scene.ngeom >= scene.maxgeom:
            return
        scene.ngeom += 1
        geom = scene.geoms[scene.ngeom - 1]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                            np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                             np.asarray(a, np.float64), np.asarray(b, np.float64))


def tcp_of(env, qpos, width):
    set_pose(env, qpos, width)
    return env.tcp_pose()[0].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="hf://datasets/lerobot/stanford_hydra_dataset")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--run", type=Path, default=None,
                        help="results/policies/<run_id> to replay alongside the demo")
    parser.add_argument("--mode", choices=("teacher_forced", "closed_loop"),
                        default="closed_loop")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--stride", type=int, default=2, help="render every Nth frame")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out", type=Path, default=Path("results/figures/replays"))
    parser.add_argument("--model-path", default=None)
    args = parser.parse_args()

    if not (args.video or args.viewer):
        args.video = True

    frames = loader.load_frames(args.source)
    episode = loader.episode_arrays(frames, args.episode)
    states = episode["state"][: args.max_steps]
    print(f"episode {args.episode}: {len(states)} frames")

    env = FrankaEEFEnv(action_mode="absolute", ik_iterations=60,
                       model_path=args.model_path)
    demo_q, demo_w, errors = demo_qpos(env, states)
    print(f"  demo IK replay error: median {np.median(errors)*1000:.4f} mm "
          f"max {errors.max()*1000:.4f} mm")

    tracks = [("demo", demo_q, demo_w)]
    if args.run:
        from src.policies.mlp_bc import load_checkpoint

        policy, metadata = load_checkpoint(args.run / "policy.pt")
        env2 = FrankaEEFEnv(model_path=args.model_path)
        pol_q, pol_w = policy_qpos(env2, policy, states, args.mode == "closed_loop")
        print(f"  policy ({metadata['subset_name']}, {args.mode}): {len(pol_q)} steps")
        tracks.append(("policy", pol_q, pol_w))

    # TCP traces, computed once up front so the camera can be framed on them.
    trace_env = FrankaEEFEnv(model_path=args.model_path)
    traces = {name: np.array([tcp_of(trace_env, q, w) for q, w in zip(qs, ws)])
              for name, qs, ws in tracks}
    allpts = np.concatenate(list(traces.values()))

    if args.viewer:
        # `from ... import ... as` so the name `mujoco` is not rebound as a
        # function local, which would shadow the module everywhere else here.
        from mujoco import viewer as mujoco_viewer

        name, qs, ws = tracks[0]
        print("  viewer: close the window to exit "
              "(macOS needs `mjpython` instead of `python`)")
        with mujoco_viewer.launch_passive(env.model, env.data) as viewer:
            step = 0
            while viewer.is_running():
                set_pose(env, qs[step % len(qs)], ws[step % len(ws)])
                viewer.sync()
                step += args.stride
        return

    import imageio.v2 as imageio

    args.out.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = allpts.mean(axis=0)
    camera.distance = max(1.1, float(np.ptp(allpts, axis=0).max()) * 2.4)
    camera.azimuth, camera.elevation = 135, -20

    n = max(len(qs) for _, qs, _ in tracks)
    suffix = f"_ep{args.episode:03d}" + (f"_{args.run.name}" if args.run else "")
    path = args.out / f"replay{suffix}.mp4"

    with imageio.get_writer(path, fps=args.fps, macro_block_size=1) as writer:
        for index in range(0, n, args.stride):
            panels = []
            for name, qs, ws in tracks:
                step = min(index, len(qs) - 1)
                set_pose(env, qs[step], ws[step])
                renderer.update_scene(env.data, camera=camera)
                add_trace(renderer.scene, traces[name][: step + 1], TRACE_RGBA[name])
                panels.append(renderer.render().copy())
            writer.append_data(np.hstack(panels) if len(panels) > 1 else panels[0])

    labels = " | ".join(f"{n} ({'blue' if n == 'demo' else 'orange'} trace)"
                        for n, _, _ in tracks)
    print(f"\nsaved {path}   [{labels}]")


if __name__ == "__main__":
    main()
