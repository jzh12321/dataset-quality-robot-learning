"""Does held-out imitation loss track task performance as training proceeds?

This is the question the whole scorer rests on. If validation loss already
located the best policy, predicting performance from dataset features would be
solving a problem that a validation split solves for free. So train one policy
on one dataset and record, at the same checkpoints, the held-out loss and the
rolled-out coverage. Any disagreement between the two curves is the gap the
scorer exists to fill, measured on a single axis with everything else fixed.

Training loss alone cannot answer it: a 0.65M-parameter network reaches a
training loss of 4e-4 on 206 episodes by memorizing them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts_lib_pusht import SCALE, decode_frames, load_table  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "policies", Path(__file__).resolve().parent / "17_pusht_policies.py")
policies = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policies)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="data/subsets/pusht/pusht_full.json")
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--history", type=int, default=2)
    parser.add_argument("--encoder", default="spatial")
    parser.add_argument("--residual", action="store_true", default=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--val-episodes", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=Path("results/pusht_tradeoff.csv"))
    args = parser.parse_args()

    table = load_table()
    definition = json.loads(Path(args.subset).read_text())
    episodes = list(definition["episode_ids"])

    # The split is by episode, not by frame: neighbouring frames are nearly
    # identical, so a frame-wise split would leak each validation frame's answer
    # into training and report a validation loss that means nothing.
    generator = np.random.default_rng(args.seed)
    order = generator.permutation(episodes)
    held, kept = list(order[:args.val_episodes]), list(order[args.val_episodes:])
    print(f"{definition['name']}: {len(kept)} train / {len(held)} held-out episodes")

    cache = Path("data/processed/pusht_frame_cache") / f"{args.image_size}"
    frames = decode_frames(cache, set(episodes), table, args.image_size)
    train_data = policies.build(kept, frames, table, args.chunk, args.history)
    val_data = policies.build(held, frames, table, args.chunk, args.history)
    baseline = policies.identity_mse(val_data[1], val_data[2])
    print(f"  {len(train_data[2])} train samples | {len(val_data[2])} held-out"
          f" | held-out identity_mse {baseline:.5f}", flush=True)

    scale = (policies.DELTA_SCALE * 2.0 / SCALE) ** 2 if args.residual else 1.0
    records = []

    def checkpoint(epoch, policy, train_loss, val_loss):
        if epoch % args.eval_every and epoch != args.epochs:
            return
        finals, maxima, successes = policies.evaluate(
            policy, episodes=args.eval_episodes, max_steps=args.max_steps,
            device=args.device, image_size=args.image_size, chunk=args.chunk,
            history=args.history, residual=args.residual)
        records.append({
            "epoch": epoch,
            "train_mse": train_loss * scale,
            "val_mse": val_loss * scale,
            "val_identity_mse": baseline,
            "val_skill": 1.0 - val_loss * scale / baseline,
            "coverage_final_mean": finals.mean(),
            "coverage_final_std": finals.std(),
            "coverage_max_mean": maxima.mean(),
            "success_rate": successes.mean(),
        })
        print(f"  [checkpoint {epoch:4d}] val_skill {records[-1]['val_skill']:+.3f}"
              f" | coverage final {finals.mean():.3f} max {maxima.mean():.3f}", flush=True)
        policy.train()

    policies.train(*train_data, chunk=args.chunk, history=args.history,
                   epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                   device=args.device, residual=args.residual, encoder=args.encoder,
                   validation=val_data, on_checkpoint=checkpoint)

    frame = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")
    print(frame.round(5).to_string(index=False))
    if len(frame) > 2:
        print(f"\nSpearman(val_mse, coverage_max) = "
              f"{frame.val_mse.corr(frame.coverage_max_mean, method='spearman'):+.3f}")
        best_loss = int(frame.loc[frame.val_mse.idxmin(), "epoch"])
        best_cov = int(frame.loc[frame.coverage_max_mean.idxmax(), "epoch"])
        print(f"best held-out loss at epoch {best_loss} | best coverage at epoch {best_cov}")


if __name__ == "__main__":
    main()
