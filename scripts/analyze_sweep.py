#!/usr/bin/env python3
"""Summarise a sweep: is the between-subset effect bigger than seed noise?

    python scripts/analyze_sweep.py
    python scripts/analyze_sweep.py --metric eef_deviation_mean_m

Reads results/scorer/sweep_results.csv and, per task, reports for each
high/low contrast:

    effect  = |mean(high) - mean(low)|          the thing you are testing
    noise   = pooled std across training seeds  the same subset, different init

An effect smaller than the noise is not evidence of anything, however clean the
subset metrics looked. This prints both so that conclusion is unavoidable.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = [("smoothness", "high_smoothness", "low_smoothness"),
             ("diversity", "high_diversity", "low_diversity"),
             ("redundancy", "high_redundancy", "low_redundancy")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "results/scorer/sweep_results.csv")
    parser.add_argument("--metric", default="val_position_l1_m",
                        help="column to treat as y (e.g. eef_deviation_mean_m)")
    args = parser.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"{args.csv} not found -- run scripts/run_sweep.py first")

    rows = [r for r in csv.DictReader(open(args.csv, newline="")) if r.get(args.metric)]
    if not rows:
        raise SystemExit(f"No rows with a value for {args.metric!r} in {args.csv}")

    by_subset = defaultdict(list)
    for row in rows:
        by_subset[(row["task"], row["subset"])].append(float(row[args.metric]))

    print(f"y = {args.metric}   ({len(rows)} runs, "
          f"{len({k for k in by_subset})} subsets)\n")

    # Noise floor: spread across seeds within one subset, pooled over subsets.
    spreads = [st.stdev(v) for v in by_subset.values() if len(v) > 1]
    seeds_per = {len(v) for v in by_subset.values()}
    if not spreads:
        print("!! only one seed per subset -- the noise floor is unmeasurable.")
        print("   Re-run with --seeds 3 or more before drawing any conclusion.\n")
        noise = None
    else:
        noise = st.mean(spreads)
        print(f"seed noise floor: mean within-subset std = {noise:.6g} "
              f"({min(seeds_per)}-{max(seeds_per)} seeds/subset)\n")

    print(f"{'task':8} {'contrast':12} {'high':>12} {'low':>12} {'effect':>12} "
          f"{'effect/noise':>13}  verdict")
    for task in sorted({t for t, _ in by_subset}):
        for label, high_key, low_key in CONTRASTS:
            highs = [v for (t, s), vals in by_subset.items() if t == task
                     and s.startswith(high_key) for v in vals]
            lows = [v for (t, s), vals in by_subset.items() if t == task
                    and s.startswith(low_key) for v in vals]
            if not highs or not lows:
                continue
            hi, lo = st.mean(highs), st.mean(lows)
            effect = abs(hi - lo)
            if noise:
                ratio = effect / noise
                verdict = ("REAL" if ratio >= 3 else
                           "suggestive" if ratio >= 1.5 else "NOT DISTINGUISHABLE")
                shown = f"{ratio:13.2f}"
            else:
                verdict, shown = "needs >1 seed", f"{'n/a':>13}"
            print(f"{task:8} {label:12} {hi:12.6g} {lo:12.6g} {effect:12.6g} "
                  f"{shown}  {verdict}")

    print(f"\n{'task':8} {'subset':22} {'mean':>12} {'std':>12} {'n':>3}")
    for (task, subset), values in sorted(by_subset.items()):
        print(f"{task:8} {subset:22} {st.mean(values):12.6g} "
              f"{(st.stdev(values) if len(values) > 1 else 0):12.6g} {len(values):3}")


if __name__ == "__main__":
    main()
