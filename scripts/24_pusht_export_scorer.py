"""Fit the final scorer, save it, and show that it beats chance.

Two jobs that belong together. The fit has to be the one that gets saved, and
the evidence has to be about that same fit rather than about a variant of it.

"Beats chance" is made concrete three ways, in increasing strength:

* against predicting the mean, which is what R-squared is measured against and
  therefore scores exactly 0;
* against the shuffled-label null -- refit the whole pipeline on a permuted
  target a few thousand times and see where the real score falls in that
  distribution. This is the honest null for a leave-one-out score, because it
  is shrunk by the regularizer exactly as the real fit is;
* against a true holdout -- fit on the first batch of subsets and predict the
  second, which was generated days later and never seen. Cross-validation
  reuses rows; this does not.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scorer.dataset_scorer import DatasetScorer  # noqa: E402

PROPERTIES = ["steps", "smoothness", "diversity", "efficiency", "pause_frac",
              "autocorr", "multimodality", "visual_eff_rank", "support_gap"]


def leave_one_out(frame, properties, *, alpha, target="val_skill"):
    """Predict every row from a fit that never saw it, refitting end to end."""
    y = np.asarray(frame[target], dtype=float)
    prediction = np.empty(len(y))
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        model = DatasetScorer.fit(frame[keep], properties, alpha=alpha, target=target)
        row = frame.iloc[i]
        prediction[i] = model.predict({n: row[n] for n in properties},
                                      int(row["n_episodes"]))["skill"]
    total = ((y - y.mean()) ** 2).sum()
    return {
        "r2": 1.0 - ((y - prediction) ** 2).sum() / total,
        "rho": float(stats.spearmanr(prediction, y).statistic),
        "mae": float(np.abs(y - prediction).mean()),
        "prediction": prediction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path,
                        default=Path("results/pusht_scorer_rows_all.csv"))
    parser.add_argument("--out", type=Path,
                        default=Path("results/scorer/pusht_scorer.json"))
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed-noise", type=float, default=0.0103)
    parser.add_argument("--null-out", type=Path,
                        default=Path("results/scorer/pusht_scorer_null.csv"))
    args = parser.parse_args()

    frame = pd.read_csv(args.rows).reset_index(drop=True)
    y = frame.val_skill.to_numpy(dtype=float)
    print(f"{len(frame)} rows | skill {y.min():.3f}-{y.max():.3f} sd {y.std(ddof=0):.4f}")

    # ---------------------------------------------------------------- the fit
    honest = leave_one_out(frame, PROPERTIES, alpha=args.alpha)
    size_only = leave_one_out(frame, [], alpha=args.alpha)
    print("\n--- leave-one-out, refitting the whole pipeline each time ---")
    print(f"  predicting the mean                R2  0.000   (what R2 is measured against)")
    print(f"  episode count alone                R2 {size_only['r2']:+.3f}"
          f"   rho {size_only['rho']:+.3f}   mae {size_only['mae']:.4f}")
    print(f"  episode count + {len(PROPERTIES)} properties     "
          f"R2 {honest['r2']:+.3f}   rho {honest['rho']:+.3f}   mae {honest['mae']:.4f}")

    # ------------------------------------------------------ the shuffled null
    generator = np.random.default_rng(0)
    null = np.empty(args.draws)
    shuffled = frame.copy()
    for draw in range(args.draws):
        shuffled["val_skill"] = generator.permutation(y)
        null[draw] = leave_one_out(shuffled, PROPERTIES, alpha=args.alpha)["r2"]
    beat = int((null >= honest["r2"]).sum())
    print(f"\n--- shuffled-label null, {args.draws} draws ---")
    print(f"  null R2: mean {null.mean():+.3f}  sd {null.std(ddof=0):.3f}  "
          f"95th pct {np.percentile(null, 95):+.3f}  max {null.max():+.3f}")
    print(f"  observed {honest['r2']:+.3f} beats {args.draws - beat}/{args.draws} "
          f"shuffles  ->  p = {(beat + 1) / (args.draws + 1):.4f}")
    print(f"  observed sits {(honest['r2'] - null.mean()) / null.std(ddof=0):.1f} "
          f"null sd above the null mean")
    args.null_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"draw": np.arange(args.draws), "null_r2": null}).to_csv(
        args.null_out, index=False)

    # ---------------------------------------------------------- a true holdout
    half = len(frame) // 2
    first, second = frame.iloc[:half], frame.iloc[half:]
    truth = second.val_skill.to_numpy(dtype=float)
    spread = ((truth - truth.mean()) ** 2).sum()
    print(f"\n--- fit on the first {half} rows, predict the last {len(second)} "
          f"(never seen, generated days later) ---")
    held = {}
    # Reported against the size-only model on the same holdout, because most of
    # what transfers is ln(n). The gap between the two rows is what the
    # properties are worth out of sample, and it is the smaller number.
    for label, columns in (("episode count alone", []),
                           (f"count + {len(PROPERTIES)} properties", PROPERTIES)):
        model = DatasetScorer.fit(first, columns, alpha=args.alpha)
        guess = np.array([model.predict({n: row[n] for n in columns},
                                        int(row["n_episodes"]))["skill"]
                          for _, row in second.iterrows()])
        rank = stats.spearmanr(guess, truth)
        held[label] = {"r2": 1 - ((truth - guess) ** 2).sum() / spread,
                       "rho": float(rank.statistic), "p": float(rank.pvalue),
                       "mae": float(np.abs(truth - guess).mean())}
        print(f"  {label:28s} R2 {held[label]['r2']:+.3f}   "
              f"rho {held[label]['rho']:+.3f}   p {rank.pvalue:.5f}   "
              f"mae {held[label]['mae']:.4f}")
    gain = (held[f"count + {len(PROPERTIES)} properties"]["r2"]
            - held["episode count alone"]["r2"])
    print(f"  what the properties add out of sample: {gain:+.3f} of R2")

    # ------------------------------------------------------------- save it
    final = DatasetScorer.fit(frame, PROPERTIES, alpha=args.alpha, record={
        "task": "pusht",
        "rows": int(len(frame)),
        "source": str(args.rows),
        "target": "val_skill = 1 - MSE/MSE_identity on 40 held-out episodes",
        "identity_mse": float(frame.val_identity_mse.iloc[0]),
        "loo_r2": round(float(honest["r2"]), 4),
        "loo_rho": round(float(honest["rho"]), 4),
        "loo_r2_episode_count_only": round(float(size_only["r2"]), 4),
        "permutation_p": round(float((beat + 1) / (args.draws + 1)), 5),
        "holdout_r2": round(float(held[f"count + {len(PROPERTIES)} properties"]["r2"]), 4),
        "holdout_rho": round(float(held[f"count + {len(PROPERTIES)} properties"]["rho"]), 4),
        "holdout_p": round(float(held[f"count + {len(PROPERTIES)} properties"]["p"]), 6),
        "holdout_r2_episode_count_only": round(float(held["episode count alone"]["r2"]), 4),
        "seed_noise_sd": args.seed_noise,
        "note": "size part and property part must be reported separately; the "
                "property weights are not per-property effect sizes",
    })
    final.save(args.out)
    print(f"\nwrote {args.out}")
    print(f"  skill = {final.size[0]:.4f} {final.size[1]:+.4f}*ln(n)  +  "
          f"sum of {len(PROPERTIES)} property terms")

    # ------------------------------------------------- show it being used
    example = frame.iloc[0]
    reloaded = DatasetScorer.load(args.out)
    answer = reloaded.predict({n: example[n] for n in PROPERTIES},
                              int(example.n_episodes))
    print(f"\nreloaded and applied to {example.subset} "
          f"({int(example.n_episodes)} episodes):")
    print(f"  predicted {answer['skill']:+.3f} "
          f"(size {answer['from_size']:+.3f}, properties {answer['from_properties']:+.3f})"
          f"  |  actual {example.val_skill:+.3f}")


if __name__ == "__main__":
    main()
