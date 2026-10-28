"""Collect the scorer's training data: one row per Push-T subset.

Each row pairs a subset's dataset features with how well a policy trained on it
does, so a scorer can later be fitted from features alone. Three choices make
the rows comparable:

* One global validation set, held out of every subset. Held-out loss is only
  comparable across subsets if the held-out episodes are the same ones.
* Subsets drawn along random directions in feature space. Sampling uniformly at
  random concentrates every feature near its mean, and sorting on one feature
  drags its correlates along; a random direction per subset spans the space
  without either bias.
* Early stopping on the held-out loss, because training loss keeps falling long
  after the policy stops improving.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts_lib_pusht import SCALE, decode_frames, load_table  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "policies", Path(__file__).resolve().parent / "17_pusht_policies.py")
policies = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policies)

FEATURES = ["steps", "smoothness", "diversity", "efficiency", "pause_frac",
            "autocorr", "multimodality", "visual_eff_rank"]


def draw_subsets(features: pd.DataFrame, pool: list[int], *, count: int, size,
                 random_share: float, seed: int, tag: str = "") -> list[dict]:
    """Subsets spanning feature space, plus a few drawn uniformly as a centre."""
    sizes = [size] if isinstance(size, int) else list(size)
    generator = np.random.default_rng(seed)
    z = features.loc[pool, FEATURES]
    z = (z - z.mean()) / z.std(ddof=0)
    plain = int(round(count * random_share))
    out = []
    for i in range(count):
        take = sizes[i % len(sizes)]
        if i < plain:
            chosen = generator.choice(pool, take, replace=False)
            direction = None
        else:
            weight = generator.normal(size=len(FEATURES))
            weight /= np.linalg.norm(weight)
            chosen = z.index[np.argsort(-(z.to_numpy() @ weight))[:take]].to_numpy()
            direction = weight.round(4).tolist()
        out.append({"name": f"sweep_{tag}{i:03d}",
                    "episode_ids": sorted(int(e) for e in chosen),
                    "direction": direction})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("results/pusht_features.csv"))
    parser.add_argument("--subsets", type=int, default=40)
    parser.add_argument("--subset-size", type=int, nargs="+", default=[50],
                        help="sizes cycled over the subsets; varying the size is what opens up the target range, because subsets of one size drawn from one pool overlap too much to differ")
    parser.add_argument("--random-share", type=float, default=0.25)
    parser.add_argument("--val-episodes", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--history", type=int, default=2)
    parser.add_argument("--encoder", default="spatial")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0,
                        help="fixes the validation split and the subset draw")
    parser.add_argument("--train-seed", type=int, default=None,
                        help="network init and batch order; defaults to --seed. "
                             "Vary this alone to measure the noise floor, since "
                             "--seed would also redraw the subsets")
    parser.add_argument("--draw-seed", type=int, default=None,
                        help="which subsets to draw; defaults to --seed. Vary this "
                             "alone to add rows to an existing round, since --seed "
                             "would also redraw the validation split and make the "
                             "held-out skill of the new rows incomparable")
    parser.add_argument("--only", type=int, nargs="+", default=None,
                        help="run just these subset indices, for repeat seeds")
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=Path("results/pusht_scorer_rows.csv"))
    args = parser.parse_args()

    table = load_table()
    features = pd.read_csv(args.features).set_index("ep")
    episodes = sorted(int(e) for e in features.index)

    generator = np.random.default_rng(args.seed)
    order = generator.permutation(episodes)
    held = sorted(int(e) for e in order[:args.val_episodes])
    pool = sorted(int(e) for e in order[args.val_episodes:])
    print(f"global validation set: {len(held)} episodes | subset pool: {len(pool)}")

    cache = Path("data/processed/pusht_frame_cache") / f"{args.image_size}"
    frames = decode_frames(cache, set(episodes), table, args.image_size)
    val_data = policies.build(held, frames, table, args.chunk, args.history)
    baseline = policies.identity_mse(val_data[1], val_data[2])
    print(f"held-out identity_mse {baseline:.5f}", flush=True)

    scale = (policies.DELTA_SCALE * 2.0 / SCALE) ** 2
    draw_seed = args.seed if args.draw_seed is None else args.draw_seed
    definitions = draw_subsets(features, pool, count=args.subsets, size=args.subset_size,
                               random_share=args.random_share, seed=draw_seed,
                               tag="" if draw_seed == args.seed else f"s{draw_seed}_")
    if args.only is not None:
        definitions = [definitions[i] for i in args.only]
    train_seed = args.seed if args.train_seed is None else args.train_seed
    Path("data/subsets/pusht/sweep").mkdir(parents=True, exist_ok=True)
    rows = []
    for index, definition in enumerate(definitions):
        chosen = definition["episode_ids"]
        describe = features.loc[chosen, FEATURES].mean()
        train_data = policies.build(chosen, frames, table, args.chunk, args.history)

        best = {"val_mse": np.inf}
        def checkpoint(epoch, policy, train_loss, val_loss, _best=best):
            if epoch % args.eval_every and epoch != args.epochs:
                return
            finals, maxima, successes = policies.evaluate(
                policy, episodes=args.eval_episodes, max_steps=args.max_steps,
                device=args.device, image_size=args.image_size, chunk=args.chunk,
                history=args.history, residual=True)
            if val_loss * scale < _best["val_mse"]:
                _best.update(epoch=epoch, val_mse=val_loss * scale,
                             train_mse=train_loss * scale,
                             coverage_final=finals.mean(), coverage_max=maxima.mean(),
                             success_rate=successes.mean())
            policy.train()

        policies.train(*train_data, chunk=args.chunk, history=args.history,
                       epochs=args.epochs, batch_size=args.batch_size, seed=train_seed,
                       device=args.device, residual=True, encoder=args.encoder,
                       validation=val_data, on_checkpoint=checkpoint)

        row = {"subset": definition["name"], "train_seed": train_seed,
               "n_episodes": len(chosen), **describe.to_dict(),
               "val_identity_mse": baseline,
               "val_skill": 1.0 - best["val_mse"] / baseline, **best}
        rows.append(row)
        Path(f"data/subsets/pusht/sweep/{definition['name']}.json").write_text(
            json.dumps({**definition, "task": "pusht",
                        "num_episodes": len(chosen)}, indent=2))
        print(f"[{index + 1:3d}/{len(definitions)}] {definition['name']} "
              f"smooth {describe.smoothness:5.2f} mult {describe.multimodality:5.1f} -> "
              f"val_skill {row['val_skill']:+.3f} @ep{best['epoch']} "
              f"cov {best['coverage_max']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)   # written as it goes

    print(f"\nwrote {args.out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
