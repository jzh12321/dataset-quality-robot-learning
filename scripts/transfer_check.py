#!/usr/bin/env python3
"""Diagnostic -- verify that real HYDRA episodes transfer onto the MuJoCo Franka.

    python scripts/transfer_check.py --episode 0

Run this before trusting any rollout number. It answers four questions and
writes two figures to results/figures/transfer_check/:

1. Is HYDRA's EEF workspace inside the Panda's reach?
2. Which Euler convention makes the recorded orientation a smooth SO(3) path?
   (checked by comparing conventions, not assumed)
3. Can IK follow the recorded absolute poses, and to what error?
4. How badly do the recorded *actions* disagree with the achieved motion?
   This is the check that shows why the targets come from state differences.

Not part of the numbered pipeline: it validates an assumption the pipeline
rests on, and is meant to be re-run whenever the dataset or the MJCF changes.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import hydra_loader as loader
from src.data import hydra_schema
from src.rollout.mujoco_franka import FrankaEEFEnv, rotation_matrix_to_rotvec

PANDA_REACH_M = 0.855


def euler_variant_to_matrix(euler, sequence, extrinsic):
    axis_index = {"x": 0, "y": 1, "z": 2}
    matrix = np.eye(3)
    for angle, axis in zip(euler, sequence):
        c, s = np.cos(angle), np.sin(angle)
        basic = [
            np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
        ][axis_index[axis]]
        matrix = basic @ matrix if extrinsic else matrix @ basic
    return matrix


def geodesic_steps(rotations):
    steps = []
    for a, b in zip(rotations[:-1], rotations[1:]):
        cosine = np.clip((np.trace(a.T @ b) - 1) / 2, -1.0, 1.0)
        steps.append(np.arccos(cosine))
    return np.array(steps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/raw/stanford_hydra_dataset")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/figures/transfer_check"))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    frames = loader.load_frames(args.source)
    episode = loader.episode_arrays(frames, args.episode)
    states, actions = episode["state"], episode["action"]
    print(f"episode {args.episode}: {len(states)} frames\n")

    # -- 1. reach --------------------------------------------------------
    distance = np.linalg.norm(states[:, :3], axis=1)
    print("1. workspace")
    print(f"   xyz range x[{states[:,0].min():.3f},{states[:,0].max():.3f}] "
          f"y[{states[:,1].min():.3f},{states[:,1].max():.3f}] "
          f"z[{states[:,2].min():.3f},{states[:,2].max():.3f}]")
    print(f"   distance from base [{distance.min():.3f}, {distance.max():.3f}] m "
          f"(Panda reach ~{PANDA_REACH_M} m) -> "
          f"{'OK' if distance.max() < PANDA_REACH_M else 'OUT OF REACH'}")

    # -- 2. Euler convention --------------------------------------------
    print("\n2. Euler convention (smoothest SO(3) path wins)")
    scores = {}
    for sequence, extrinsic in itertools.product(["xyz", "zyx"], [True, False]):
        rotations = [euler_variant_to_matrix(e, sequence, extrinsic) for e in states[:, 3:6]]
        steps = geodesic_steps(rotations)
        label = f"{sequence} {'extrinsic' if extrinsic else 'intrinsic'}"
        scores[label] = np.median(steps)
        print(f"   {label:16} median {np.median(steps):.5f} rad | "
              f"p99 {np.percentile(steps,99):.4f} | jumps>0.5rad {int((steps>0.5).sum())}")
    best = min(scores, key=scores.get)
    expected = hydra_schema.EULER_CONVENTION.replace("_", " ")
    print(f"   -> smoothest: {best}   (schema assumes: {expected})")

    # -- 3. IK feasibility ----------------------------------------------
    print("\n3. IK over the recorded absolute poses")
    env = FrankaEEFEnv(action_mode="absolute", ik_iterations=60,
                       model_path=args.model_path)
    env.reset()
    achieved, residuals = [], []
    for state in states:
        rotvec = rotation_matrix_to_rotvec(hydra_schema.state_rotation(state))
        residuals.append(env._ik_step(hydra_schema.state_position(state), rotvec))
        achieved.append(env.tcp_pose()[0].copy())
    achieved = np.array(achieved)
    error = np.linalg.norm(achieved - states[:, :3], axis=1)
    print(f"   ik_residual  median {np.median(residuals):.2e}  max {np.max(residuals):.2e}")
    print(f"   position err median {np.median(error)*1000:.4f} mm  "
          f"p99 {np.percentile(error,99)*1000:.4f} mm  max {error.max()*1000:.4f} mm")

    # -- 4. commanded action vs achieved motion --------------------------
    print("\n4. recorded action vs achieved state delta")
    achieved_delta = np.diff(states[:, :3], axis=0)
    commanded = actions[:-1, :3]
    for dim, name in enumerate("xyz"):
        denominator = np.dot(commanded[:, dim], commanded[:, dim])
        scale = np.dot(commanded[:, dim], achieved_delta[:, dim]) / max(denominator, 1e-12)
        correlation = np.corrcoef(commanded[:, dim], achieved_delta[:, dim])[0, 1]
        print(f"   {name}: corr {correlation:+.3f}  achieved/commanded scale {scale:.3f}")
    drift = np.linalg.norm(
        states[0, :3] + np.cumsum(commanded, axis=0)[-1] - states[-1, :3]
    )
    print(f"   integrating actions drifts {drift:.3f} m over the episode")
    print("   -> targets use state differences, not actions (see hydra_schema)")

    if args.no_figures:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.out.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(14, 4.2))
    axis3d = figure.add_subplot(131, projection="3d")
    axis3d.plot(*states[:, :3].T, lw=1.2, label="real HYDRA EEF")
    axis3d.plot(*achieved.T, lw=0.9, ls="--", label="MuJoCo achieved")
    axis3d.set_title("EEF path"); axis3d.legend(fontsize=8)
    axis3d.set_xlabel("x"); axis3d.set_ylabel("y"); axis3d.set_zlabel("z")

    axis_pos = figure.add_subplot(132)
    for dim, name in enumerate("xyz"):
        axis_pos.plot(states[:, dim], lw=1, label=f"{name}")
    axis_pos.set_title("absolute position"); axis_pos.set_xlabel("frame")
    axis_pos.legend(fontsize=8)

    axis_err = figure.add_subplot(133)
    axis_err.plot(error * 1000, lw=0.9, color="crimson")
    axis_err.set_title(f"IK tracking error (median {np.median(error)*1000:.3f} mm)")
    axis_err.set_xlabel("frame"); axis_err.set_ylabel("mm")

    plt.tight_layout()
    path = args.out / f"transfer_check_ep{args.episode:03d}.png"
    plt.savefig(path, dpi=110, bbox_inches="tight")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
