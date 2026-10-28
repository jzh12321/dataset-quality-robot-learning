"""Two Push-T demonstrations from opposite ends of the smoothness range.

The background is the episode's own last video frame rather than a redrawn
scene: `lerobot/pusht` stores only the pusher position, so the block's pose
cannot be recovered from the table, and drawing it from a guess is how an
earlier version of this figure ended up showing a finished episode as a failure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts_lib_pusht import SCALE, decode_frames, load_table  # noqa: E402


def panel(axis, frame, agent, label, stats):
    size = frame.shape[0]
    axis.imshow(frame, extent=(0, size, size, 0), interpolation="bilinear")
    # agent_pos is in the 0..512 simulator frame; the video is size x size.
    track = agent * size / SCALE
    axis.plot(track[:, 0], track[:, 1], color="#1f4ed8", linewidth=1.6,
              alpha=0.9, solid_capstyle="round", label="pusher path")
    axis.scatter(*track[0], s=48, color="#1f4ed8", zorder=3, label="start")
    axis.scatter(*track[-1], s=70, color="#ea580c", marker="*", zorder=3, label="end")
    axis.set_xlim(0, size); axis.set_ylim(size, 0)
    axis.set_xticks([]); axis.set_yticks([])
    axis.set_title(f"{label}\n{stats}", fontsize=10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("results/pusht_features.csv"))
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--out", type=Path, default=Path("results/figures/pusht_demo_trajectories.png"))
    args = parser.parse_args()

    table = load_table()
    features = pd.read_csv(args.features).set_index("ep")
    chosen = {"smoothest": int(features.smoothness.idxmin()),
              "roughest": int(features.smoothness.idxmax())}
    cache = Path("data/processed/pusht_frame_cache") / f"{args.image_size}"
    frames = decode_frames(cache, set(chosen.values()), table, args.image_size)

    figure, axes = plt.subplots(1, 2, figsize=(9, 5.4))
    for axis, (label, episode) in zip(axes, chosen.items()):
        rows = table[table.episode_index == episode].sort_values("frame_index")
        agent = np.stack(rows["observation.state"].to_numpy()).astype(float)
        row = features.loc[episode]
        stats = (f"ep {episode} · {int(row.steps)} steps · "
                 f"smoothness {row.smoothness:.1f} px/step\n"
                 f"final coverage {rows['next.reward'].iloc[-1]:.2f}")
        panel(axis, frames[episode][-1], agent, label, stats)
    axes[0].legend(loc="lower left", fontsize=8, framealpha=0.85)
    figure.suptitle("Push-T: human demonstrations at opposite ends of the smoothness range\n"
                    "background is each episode's final frame — grey block, green goal",
                    fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=170, bbox_inches="tight")
    print(f"wrote {args.out}")
    for label, episode in chosen.items():
        rows = table[table.episode_index == episode]
        print(f"  {label:10s} ep {episode:3d}  smoothness {features.loc[episode].smoothness:5.2f}"
              f"  final coverage {rows['next.reward'].iloc[-1]:.3f}")


if __name__ == "__main__":
    main()
