"""Fit the scorer and report what it actually knows.

Subset size dominates downstream skill, so a single R2 over all rows mostly
measures "more episodes is better" and says nothing about whether the dataset
descriptors carry information. The report therefore has two halves:

* the whole-sample fit, with ``log(n_episodes)`` alone as the reference the
  features have to beat;
* a stratified fit, with target and features centred within each subset size.
  That removes any size effect, monotone or not, and whatever is left is the
  part a scorer could not have guessed from the episode count.

Every R2 is leave-one-out, every p-value is a permutation null on the same
statistic, and the seed-noise floor is printed beside the target spread so a
reported R2 can be read against what is explainable rather than against 1.0.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FEATURES = ["steps", "smoothness", "diversity", "efficiency", "pause_frac",
            "autocorr", "multimodality", "visual_eff_rank", "support_gap"]
ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def ridge_loo(X, y, alpha=1.0):
    """Leave-one-out R2 and rank correlation, standardizing inside each fold."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    prediction = np.empty(len(y))
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        xt, yt = X[keep], y[keep]
        mean, sd = xt.mean(axis=0), xt.std(axis=0, ddof=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        zt = (xt - mean) / sd
        weight = np.linalg.solve(zt.T @ zt + alpha * np.eye(X.shape[1]),
                                 zt.T @ (yt - yt.mean()))
        prediction[i] = ((X[i] - mean) / sd) @ weight + yt.mean()
    r2 = 1.0 - ((y - prediction) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return r2, float(stats.spearmanr(prediction, y).statistic)


def permutation_p(X, y, *, alpha=1.0, draws=2000, seed=0):
    """How often a shuffled target reaches this R2. Shuffles the same statistic."""
    observed = ridge_loo(X, y, alpha)[0]
    generator = np.random.default_rng(seed)
    hits = sum(ridge_loo(X, generator.permutation(y), alpha)[0] >= observed
               for _ in range(draws))
    return observed, (hits + 1) / (draws + 1)


def report(label, X, y, *, draws):
    r2, rho = ridge_loo(X, y)
    _, p = permutation_p(X, y, draws=draws)
    print(f"  {label:34s} LOO R2 {r2:+.3f}  rho {rho:+.3f}  perm p {p:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("results/pusht_scorer_rows_v2.csv"))
    parser.add_argument("--target", default="val_skill")
    parser.add_argument("--seed-noise", type=float, default=0.0103,
                        help="sd of the target across training seeds at one subset")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()

    rows = pd.read_csv(args.rows)
    present = [f for f in FEATURES if f in rows]
    y = rows[args.target].to_numpy(dtype=float)
    print(f"{len(rows)} rows | {args.target} {y.min():.3f}-{y.max():.3f} "
          f"sd {y.std(ddof=0):.4f}")

    print("\n--- subset size, the nuisance variable ---")
    print(rows.groupby("n_episodes")[args.target]
          .agg(["count", "mean", "std"]).round(4).to_string())
    size = stats.spearmanr(rows.n_episodes, y)
    print(f"  rho(n_episodes, {args.target}) = {size.statistic:+.3f}  p {size.pvalue:.3g}")

    print("\n--- whole sample: can the features beat the episode count? ---")
    log_size = np.log(rows.n_episodes.to_numpy(dtype=float))[:, None]
    report("log size alone", log_size, y, draws=args.draws)
    report("log size + features", np.column_stack([log_size, rows[present]]), y,
           draws=args.draws)

    print("\n--- stratified by size: the part size cannot explain ---")
    centred = rows.copy()
    group = centred.groupby("n_episodes")
    target = y - group[args.target].transform("mean").to_numpy()
    for feature in present:
        centred[feature] = centred[feature] - group[feature].transform("mean")
    ceiling = 1.0 - (args.seed_noise / target.std(ddof=0)) ** 2
    print(f"  target sd {target.std(ddof=0):.4f} vs seed noise {args.seed_noise:.4f}"
          f"  ->  {ceiling:.1%} explainable")
    for feature in present:
        r = stats.spearmanr(centred[feature], target)
        mark = "  <--" if r.pvalue < 0.05 else ""
        print(f"    {feature:18s} rho {r.statistic:+.3f}  p {r.pvalue:.3g}{mark}")
    report("all features", centred[present].to_numpy(), target, draws=args.draws)
    for feature in present:
        r = stats.spearmanr(centred[feature], target)
        if r.pvalue < 0.05:
            report(f"{feature} alone", centred[[feature]].to_numpy(), target,
                   draws=args.draws)

    print("\n--- alpha sensitivity (a sign that flips here means no signal) ---")
    line = "  ".join(f"{a:g}:{ridge_loo(centred[present], target, a)[0]:+.3f}"
                     for a in ALPHAS)
    print(f"  stratified, all features   {line}")


if __name__ == "__main__":
    main()
