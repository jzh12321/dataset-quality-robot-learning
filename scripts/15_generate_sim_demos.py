"""Generate scripted demonstrations in the proxy coffee scene.

Why this exists: HYDRA ships no object poses, no camera calibration and no
success signal, so a policy trained on it can only ever be scored against a
proxy. Demonstrations generated here are rendered by the *same* simulator that
later evaluates the policy, so training and evaluation images come from one
distribution and `task_success` is a real binary outcome.

The second reason is the one the real data cannot give us. Across HYDRA's 250
coffee episodes, temporal smoothness and action diversity correlate at r =
0.79: observationally their effects can never be separated. Here they are two
independent knobs, applied at different frequencies.

    --route-jitter   displaces the free waypoints  -> action diversity
    --roughness      displaces every step          -> temporal smoothness

Roughness tapers to zero at every waypoint, so a rough demonstration still
grasps and places -- it is a sloppier route to the same success, which is what
a low-quality human demonstration actually looks like. Episodes that fail the
task are discarded, so a generated dataset holds successful demos only.

Writes data/generated/<name>/ in the LeRobot layout the loaders expect, plus
pre-rendered frame caches so training never looks for an MP4.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_descriptions import panda_mj_description

from src.data import hydra_schema
from src.rollout.coffee_proxy_scene import build_coffee_proxy_scene
from src.rollout.mujoco_franka import FrankaEEFEnv

CAMERAS = ("observation.images.image", "observation.images.wrist_image")
TASK_TEXT = "make a cup of coffee with the keurig machine"

GOAL_XY = (0.45, -0.22)
BUTTON_XYZ = (0.50, 0.0, 0.49)
CUP_Z = 0.30
GRASP_Z = 0.335
# The carried cup hangs ~0.09 m below the TCP and the machine's top face is at
# z=0.44, so a transit height of 0.46 drove the cup straight through it (the cup
# was ejected at 3.9 m/s mid-carry). Clear the machine by the full hang depth.
CLEAR_Z = 0.56
PLACE_Z = 0.34
OPEN, SHUT = 1.0, 0.0


def plan_waypoints(cup_xy, rng, route_jitter):
    """Nine waypoints for grasp, carry, place, press.

    Only the free waypoints are displaced. Jittering the grasp or the place
    pose would change whether the demonstration succeeds at all, which would
    confound route diversity with demonstration competence -- the two things
    this study needs to keep apart.
    """
    def free(x, y, z):
        dx, dy = rng.normal(0.0, route_jitter, size=2)
        return (x + dx, y + dy, z + abs(rng.normal(0.0, route_jitter)))

    cx, cy = cup_xy
    gx, gy = GOAL_XY
    return [
        (free(cx, cy, CLEAR_Z), OPEN, 0),
        ((cx, cy, GRASP_Z), OPEN, 0),
        ((cx, cy, GRASP_Z), SHUT, 12),
        (free(cx, cy, CLEAR_Z), SHUT, 0),
        (free(gx, gy, CLEAR_Z), SHUT, 0),
        ((gx, gy, PLACE_Z), SHUT, 0),
        ((gx, gy, PLACE_Z), OPEN, 6),
        (free(gx, gy, CLEAR_Z), OPEN, 0),
        (BUTTON_XYZ, OPEN, 36),
    ]


def densify(waypoints, steps_per_segment, roughness, rng):
    """Interpolate the waypoints and add per-step noise between them.

    The noise is weighted by sin(pi*u) within each segment, so it vanishes at
    both endpoints. A rough demonstration wanders on the way but still arrives.
    """
    positions, grippers = [], []
    for index, (point, gripper, dwell) in enumerate(waypoints):
        # Dwell at this waypoint *before* departing it. The gripper needs time
        # to actually close on the cup while the arm is still: closing during
        # the lift leaves the cup on the table, because the fingers are only
        # part-way shut as the hand departs.
        for _ in range(dwell):
            positions.append(np.array(point))
            grippers.append(gripper)
        if index + 1 == len(waypoints):
            break
        end = np.array(waypoints[index + 1][0])
        for step in range(steps_per_segment):
            u = step / steps_per_segment
            sample = np.array(point) * (1.0 - u) + end * u
            if roughness > 0.0:
                sample = sample + rng.normal(0.0, roughness, size=3) * np.sin(np.pi * u)
            positions.append(sample)
            grippers.append(gripper)
    return np.array(positions), np.array(grippers)


def generate_episode(env, cup_xy, rng, *, route_jitter, roughness,
                     steps_per_segment, image_size, control_hz):
    """Execute one scripted demonstration and record it in HYDRA's format."""
    env.reset()
    env.set_proxy_cup_xy(*cup_xy)
    _, home_rotvec = env.tcp_pose()
    hold = _rotvec_matrix(home_rotvec)

    waypoints = plan_waypoints(cup_xy, rng, route_jitter)
    positions, grippers = densify(waypoints, steps_per_segment, roughness, rng)

    states, actions, main_frames, wrist_frames = [], [], [], []
    previous_position = None
    success = False
    for position, gripper in zip(positions, grippers):
        tcp_position, tcp_rotvec = env.tcp_pose()
        states.append(np.concatenate([
            tcp_position, hydra_schema.matrix_to_euler(_rotvec_matrix(tcp_rotvec)),
            [0.0], [env.gripper_width()],
        ]))
        delta = position - tcp_position if previous_position is None else position - previous_position
        actions.append(np.concatenate([delta, np.zeros(3), [gripper]]))
        main, wrist = env.render_vision_views(image_size)
        main_frames.append(main)
        wrist_frames.append(wrist)

        env.step_pose_absolute(position, hold, gripper=gripper)
        status = env.step_proxy_coffee_task(1.0 / control_hz)
        if status is not None and status.get("task_success"):
            success = True
        previous_position = position

    return {
        "state": np.array(states, dtype=np.float32),
        "action": np.array(actions, dtype=np.float32),
        "main": np.array(main_frames, dtype=np.uint8),
        "wrist": np.array(wrist_frames, dtype=np.uint8),
        "success": success,
    }


def _rotvec_matrix(rotvec):
    """Rotation vector -> matrix, via the schema's Euler helpers."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3)
    axis = np.asarray(rotvec, dtype=float) / theta
    cross = np.array([[0.0, -axis[2], axis[1]],
                      [axis[2], 0.0, -axis[0]],
                      [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(theta) * cross + (1.0 - np.cos(theta)) * (cross @ cross)


def write_dataset(root, name, episodes, image_size, control_hz, cache_root):
    """Write the LeRobot layout plus the frame caches training reads."""
    dataset_dir = root / name
    (dataset_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    cache_dir = cache_root / name / f"{image_size[0]}x{image_size[1]}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows, episode_rows = [], []
    for episode_id, episode in enumerate(episodes):
        length = len(episode["state"])
        for frame_index in range(length):
            rows.append({
                "episode_index": episode_id,
                "frame_index": frame_index,
                "index": len(rows),
                "timestamp": frame_index / control_hz,
                "task_index": 0,
                "observation.state": episode["state"][frame_index],
                "action": episode["action"][frame_index],
            })
        episode_row = {"episode_index": episode_id, "length": length}
        for camera in CAMERAS:
            episode_row[f"videos/{camera}/file_index"] = 0
            episode_row[f"videos/{camera}/chunk_index"] = 0
            episode_row[f"videos/{camera}/from_timestamp"] = 0.0
        episode_rows.append(episode_row)
        # The vision dataset drops the last transition, so cache length - 1.
        np.save(cache_dir / f"episode-{episode_id:06d}-main.npy", episode["main"][:length - 1])
        np.save(cache_dir / f"episode-{episode_id:06d}-wrist.npy", episode["wrist"][:length - 1])

    pd.DataFrame(rows).to_parquet(dataset_dir / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame(episode_rows).to_parquet(
        dataset_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    tasks = pd.DataFrame({"task_index": [0]}, index=pd.Index([TASK_TEXT], name="task"))
    tasks.to_parquet(dataset_dir / "meta" / "tasks.parquet")
    (dataset_dir / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "robot_type": "panda_sim_proxy",
        "total_episodes": len(episodes), "total_frames": len(rows),
        "fps": control_hz, "generated": True,
    }, indent=2))
    return dataset_dir, cache_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="dataset name, e.g. sim_smooth_n50")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--route-jitter", type=float, default=0.01,
                        help="waypoint displacement std (m) -> action diversity")
    parser.add_argument("--roughness", type=float, default=0.0,
                        help="per-step displacement std (m) -> inverse smoothness")
    parser.add_argument("--steps-per-segment", type=int, default=18)
    parser.add_argument("--cup-jitter", type=float, default=0.06,
                        help="cup start position spread (m); 0 memorizes one spot")
    parser.add_argument("--image-size", type=int, nargs=2, default=(96, 128))
    parser.add_argument("--control-hz", type=float, default=10.0)
    parser.add_argument("--gripper-closed-width", type=float, default=0.045,
                        help="finger separation a closed command drives to (m); "
                             "just inside the 0.06 m cup so the servo grips "
                             "rather than squeezing it out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/generated"))
    parser.add_argument("--subset-dir", type=Path, default=Path("data/subsets"))
    parser.add_argument("--max-attempts-per-episode", type=int, default=4)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    scene = build_coffee_proxy_scene(str(panda_mj_description.MJCF_PATH))
    # 60 IK iterations, not the 6 used for online control: these are scripted
    # demonstrations, so the arm should track the plan rather than lag it.
    env = FrankaEEFEnv(model_path=str(scene), seed=args.seed,
                       control_hz=args.control_hz, ik_iterations=60,
                       gripper_closed_width=args.gripper_closed_width)
    image_size = (int(args.image_size[0]), int(args.image_size[1]))

    print(f"generating {args.episodes} episodes | route_jitter={args.route_jitter} "
          f"roughness={args.roughness} | images {image_size[0]}x{image_size[1]}", flush=True)

    episodes, attempts, failures = [], 0, 0
    while len(episodes) < args.episodes:
        attempts += 1
        if attempts > args.episodes * args.max_attempts_per_episode:
            break
        cup_xy = (0.42 + rng.uniform(-args.cup_jitter, args.cup_jitter),
                  0.25 + rng.uniform(-args.cup_jitter, args.cup_jitter))
        episode = generate_episode(
            env, cup_xy, rng, route_jitter=args.route_jitter,
            roughness=args.roughness, steps_per_segment=args.steps_per_segment,
            image_size=image_size, control_hz=args.control_hz)
        if not episode["success"]:
            failures += 1
            continue
        episodes.append(episode)
        if len(episodes) % 10 == 0:
            print(f"  {len(episodes)}/{args.episodes} kept "
                  f"({failures} discarded)", flush=True)

    if not episodes:
        raise SystemExit(
            f"no episode succeeded in {attempts} attempts -- the scripted plan "
            f"does not solve the task; fix the waypoints before generating data")

    dataset_dir, cache_dir = write_dataset(
        args.out, args.name, episodes, image_size, args.control_hz,
        Path("data/processed/vision_frame_cache"))

    subset_dir = args.subset_dir / "coffee"
    subset_dir.mkdir(parents=True, exist_ok=True)
    definition = {
        "name": args.name, "task": TASK_TEXT, "task_index": 0,
        "selection_method": "generated_scripted",
        "num_episodes": len(episodes),
        "generation": {"route_jitter": args.route_jitter,
                       "roughness": args.roughness,
                       "cup_jitter": args.cup_jitter,
                       "steps_per_segment": args.steps_per_segment,
                       "seed": args.seed,
                       "attempts": attempts, "discarded": failures},
        "episode_ids": list(range(len(episodes))),
    }
    (subset_dir / f"{args.name}.json").write_text(json.dumps(definition, indent=2))

    lengths = [len(e["state"]) for e in episodes]
    print(f"\nkept {len(episodes)}/{attempts} attempts ({failures} discarded)")
    print(f"  steps per episode: {min(lengths)}-{max(lengths)}")
    print(f"  dataset:  {dataset_dir}")
    print(f"  cache:    {cache_dir}")
    print(f"  subset:   {subset_dir / (args.name + '.json')}")


if __name__ == "__main__":
    main()
