"""Per-episode features for Push-T, aligned with the HYDRA feature table.

The point of the table is to decide which dataset descriptors are independent
enough to be worth feeding a scorer. Two of them are new here: neighbour action
dispersion, which asks how ambiguous the demonstrated action is given the
observation, and the effective rank of the image embeddings, which is the only
descriptor that looks at pixels rather than at the action stream.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts_lib_pusht import decode_frames, load_table  # noqa: E402
from src.metrics.action_multimodality import neighbour_spread  # noqa: E402
from src.metrics.visual_diversity import image_embedding, visual_diversity  # noqa: E402


def motion_features(action: np.ndarray) -> dict:
    """Descriptors of one episode's action stream.

    All of them are scale-dependent in the same way, which is the point: the
    redundancy report has to see that so it can report it.
    """
    delta = np.diff(action, axis=0)
    step = np.linalg.norm(delta, axis=1)
    path = float(step.sum())
    net = float(np.linalg.norm(action[-1] - action[0]))
    centred = action - action.mean(axis=0)
    # Lag-1 autocorrelation of the step vectors: does the motion keep its heading?
    if len(delta) > 1:
        a, b = delta[:-1], delta[1:]
        denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        keep = denominator > 1e-9
        autocorr = float(((a * b).sum(axis=1)[keep] / denominator[keep]).mean()) if keep.any() else 0.0
    else:
        autocorr = 0.0
    return {
        "steps": len(action),
        "smoothness": float(step.mean()),
        "jerk": float(np.linalg.norm(np.diff(delta, axis=0), axis=1).mean()) if len(delta) > 1 else 0.0,
        "diversity": float(action.var(axis=0).mean()),
        "path_len": path,
        "extent": float(np.linalg.norm(action.max(axis=0) - action.min(axis=0))),
        "efficiency": net / path if path > 0 else 0.0,
        "pause_frac": float((step < 0.1 * np.median(step)).mean()) if len(step) else 0.0,
        "autocorr": autocorr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--neighbours", type=int, default=12)
    parser.add_argument("--per-episode", type=int, default=40,
                        help="rows queried per episode for the neighbour search")
    parser.add_argument("--out", type=Path, default=Path("results/pusht_features.csv"))
    args = parser.parse_args()

    table = load_table()
    episodes = sorted(int(e) for e in table.episode_index.unique())
    cache = Path("data/processed/pusht_frame_cache") / f"{args.image_size}"
    frames = decode_frames(cache, set(episodes), table, args.image_size)

    rows, actions, owners, stacked = [], [], [], []
    for episode in episodes:
        source = table[table.episode_index == episode].sort_values("frame_index")
        action = np.stack(source["action"].to_numpy()).astype(np.float64)
        record = {"ep": episode, **motion_features(action)}
        clip = frames[episode]
        record["visual_eff_rank"] = visual_diversity(image_embedding(clip))["effective_rank"]
        rows.append(record)
        n = min(len(action), len(clip))
        actions.append(action[:n]); stacked.append(clip[:n])
        owners.append(np.full(n, episode))

    # Neighbours have to be found in one shared observation space, so the
    # embedding is fitted across every episode at once rather than per episode.
    print("  embedding all frames for the neighbour search ...", flush=True)
    embedding = image_embedding(np.concatenate(stacked))
    every_action = np.concatenate(actions)
    owner = np.concatenate(owners)
    # Query a fixed number of rows per episode so a long episode does not get a
    # better-estimated mean than a short one, then average within each episode.
    generator = np.random.default_rng(0)
    queries = np.concatenate([
        generator.choice(np.flatnonzero(owner == record["ep"]),
                         min(args.per_episode, int((owner == record["ep"]).sum())),
                         replace=False)
        for record in rows])
    spread, queried = neighbour_spread(embedding, every_action, owner,
                                       k=args.neighbours, queries=queries)
    for record in rows:
        record["multimodality"] = float(spread[owner[queried] == record["ep"]].mean())

    frame = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(frame)} episodes, {frame.shape[1] - 1} features)")
    print(frame.describe().T.round(4).to_string())


if __name__ == "__main__":
    main()
