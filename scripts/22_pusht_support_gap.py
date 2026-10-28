"""How far is the validation set from the nearest frame a subset actually shows?

The motion features describe a subset on its own terms. This one describes it
relative to what it will be tested on: for every validation frame, the distance
to the closest frame in the subset, averaged. A subset whose frames crowd one
corner of the observation space leaves the rest of the validation set
unsupported, and no amount of training fixes an observation never seen.

The subset draw is regenerated from the sweep's own arguments rather than read
back from disk, because a later sweep overwrites the saved subset files under
the same names.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts_lib_pusht import decode_frames, load_table  # noqa: E402
from src.metrics.visual_diversity import image_embedding  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "sweep", Path(__file__).resolve().parent / "21_pusht_scorer_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)

CHUNK = 256


def nearest_distance(query: np.ndarray, pool: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """Distance from each query row to its closest row in pool."""
    pool_square = (pool ** 2).sum(axis=1)
    out = np.empty(len(query))
    for start in range(0, len(query), chunk):
        block = query[start:start + chunk]
        distance = (pool_square[None, :] + (block ** 2).sum(axis=1)[:, None]
                    - 2.0 * block @ pool.T)
        out[start:start + chunk] = np.sqrt(np.clip(distance.min(axis=1), 0.0, None))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True,
                        help="scorer rows csv to add a support_gap column to")
    parser.add_argument("--features", type=Path, default=Path("results/pusht_features.csv"))
    parser.add_argument("--subsets", type=int, required=True)
    parser.add_argument("--subset-size", type=int, nargs="+", required=True)
    parser.add_argument("--random-share", type=float, default=0.25)
    parser.add_argument("--val-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draw-seed", type=int, default=None,
                        help="the sweep's --draw-seed, if it used one")
    parser.add_argument("--image-size", type=int, default=96)
    args = parser.parse_args()

    table = load_table()
    features = pd.read_csv(args.features).set_index("ep")
    episodes = sorted(int(e) for e in features.index)

    # Same permutation as the sweep, so the held-out episodes are the same ones.
    order = np.random.default_rng(args.seed).permutation(episodes)
    held = sorted(int(e) for e in order[:args.val_episodes])
    pool = sorted(int(e) for e in order[args.val_episodes:])

    cache = Path("data/processed/pusht_frame_cache") / f"{args.image_size}"
    frames = decode_frames(cache, set(episodes), table, args.image_size)

    owner = np.concatenate([np.full(len(frames[e]), e) for e in episodes])
    embedding = image_embedding(np.concatenate([frames[e] for e in episodes]))
    val_rows = embedding[np.isin(owner, held)]

    draw_seed = args.seed if args.draw_seed is None else args.draw_seed
    definitions = sweep.draw_subsets(features, pool, count=args.subsets,
                                     size=args.subset_size,
                                     random_share=args.random_share, seed=draw_seed,
                                     tag="" if draw_seed == args.seed else f"s{draw_seed}_")
    gap = {}
    for definition in definitions:
        train_rows = embedding[np.isin(owner, definition["episode_ids"])]
        gap[definition["name"]] = float(nearest_distance(val_rows, train_rows).mean())

    rows = pd.read_csv(args.rows)
    rows["support_gap"] = rows.subset.map(gap)
    missing = int(rows.support_gap.isna().sum())
    rows.to_csv(args.rows, index=False)
    print(f"wrote {args.rows}  ({len(rows)} rows, {missing} unmatched)")
    print(f"support_gap {rows.support_gap.min():.4f}-{rows.support_gap.max():.4f} "
          f"sd {rows.support_gap.std(ddof=0):.4f}")


if __name__ == "__main__":
    main()
