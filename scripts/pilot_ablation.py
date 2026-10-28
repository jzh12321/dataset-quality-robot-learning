#!/usr/bin/env python3
"""Pilot: settle the BC design choices by measuring, on a fixed evaluation set.

    python scripts/pilot_ablation.py --seeds 3

The decision criterion is NOT raw policy accuracy. It is **effect / noise**:

    effect = |y(high_smoothness) - y(low_smoothness)|   the thing being studied
    noise  = spread of y across training seeds           the floor it must beat

A configuration that makes the policy more accurate but does not separate the
two subsets is useless for this project; one that separates them is useful even
if its absolute error is mediocre. Every variant is scored on the SAME held-out
episodes, so differences are attributable to the training subset.

Writes results/scorer/pilot_ablation.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "make a cup of coffee with the keurig machine"
SUBSETS = ["high_smoothness_100", "low_smoothness_100"]

VARIANTS = {
    "baseline":        {"obs_history": 1, "rotation_weight": 1.0},
    "history4":        {"obs_history": 4, "rotation_weight": 1.0},
    "no_rotation":     {"obs_history": 1, "rotation_weight": 0.0},
    "history4_norot":  {"obs_history": 4, "rotation_weight": 0.0},
    "history8_norot":  {"obs_history": 8, "rotation_weight": 0.0},
}
FIELDS = ["variant", "subset", "seed", "val_position_l1_m", "stay_put_position_l1_m",
          "best_epoch", "epochs_run", "val_rotation_nmse", "val_gripper_nmse", "seconds"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="hf://datasets/lerobot/stanford_hydra_dataset")
    parser.add_argument("--eval-episodes", type=Path,
                        default=ROOT / "data/processed/eval_episodes_coffee.json")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "results/scorer/pilot_ablation.csv")
    parser.add_argument("--policies-dir", type=Path, default=ROOT / "results/policies/pilot")
    parser.add_argument("--variants", default=None, help="comma list; default all")
    args = parser.parse_args()

    names = args.variants.split(",") if args.variants else list(VARIANTS)
    jobs = [(v, s, seed) for v in names for s in SUBSETS for seed in range(args.seeds)]
    print(f"{len(names)} variants x {len(SUBSETS)} subsets x {args.seeds} seeds "
          f"= {len(jobs)} runs\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    handle = open(args.out, "w", newline="")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()

    for index, (variant, subset, seed) in enumerate(jobs, 1):
        run_id = f"pilot__{variant}__{subset}__seed{seed}"
        started = time.time()
        cmd = [sys.executable, str(ROOT / "scripts/05_train_policy.py"),
               "--source", args.source,
               "--subset", str(ROOT / "data/subsets" / TASK / f"{subset}.json"),
               "--eval-episodes", str(args.eval_episodes),
               "--seed", str(seed), "--out", str(args.policies_dir), "--run-id", run_id,
               "--set", f"epochs={args.epochs}",
               "--set", f"early_stopping_patience={args.patience}"]
        for key, value in VARIANTS[variant].items():
            cmd += ["--set", f"{key}={value}"]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[{index}/{len(jobs)}] {run_id} FAILED\n{result.stdout[-700:]}{result.stderr[-700:]}")
            continue

        config = json.loads((args.policies_dir / run_id / "config.json").read_text())
        final, baseline = config.get("final", {}), config.get("stay_put_baseline", {})
        log = list(csv.DictReader(open(args.policies_dir / run_id / "train_log.csv")))
        best_epoch = int(float(log[-1].get("best_epoch", len(log))))
        best = min(log, key=lambda r: float(r["val_position_l1_m"]))
        row = {
            "variant": variant, "subset": subset, "seed": seed,
            "val_position_l1_m": float(best["val_position_l1_m"]),
            "stay_put_position_l1_m": baseline.get("position_l1_m"),
            "best_epoch": best_epoch, "epochs_run": len(log),
            "val_rotation_nmse": best.get("val_rotation_nmse"),
            "val_gripper_nmse": best.get("val_gripper_nmse"),
            "seconds": round(time.time() - started, 1),
        }
        writer.writerow(row); handle.flush()
        print(f"[{index}/{len(jobs)}] {variant:16} {subset:20} seed{seed} "
              f"pos_L1={row['val_position_l1_m']*1000:6.3f}mm "
              f"best_ep={best_epoch:3}/{len(log):3} ({row['seconds']:.0f}s)")

    handle.close()
    summarise(args.out)


def summarise(path: Path) -> None:
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(list)
    for r in rows:
        by[(r["variant"], r["subset"])].append(float(r["val_position_l1_m"]) * 1000)
    stop = defaultdict(list)
    for r in rows:
        stop[r["variant"]].append(int(r["best_epoch"]))

    print(f"\n{'variant':17} {'high(mm)':>10} {'low(mm)':>10} {'effect':>9} "
          f"{'noise':>9} {'effect/noise':>13} {'best_epoch':>11}")
    for variant in dict.fromkeys(r["variant"] for r in rows):
        hi = by.get((variant, "high_smoothness_100"), [])
        lo = by.get((variant, "low_smoothness_100"), [])
        if not hi or not lo:
            continue
        spreads = [st.stdev(v) for v in (hi, lo) if len(v) > 1]
        noise = st.mean(spreads) if spreads else float("nan")
        effect = abs(st.mean(hi) - st.mean(lo))
        ratio = effect / noise if noise and noise == noise else float("nan")
        print(f"{variant:17} {st.mean(hi):10.3f} {st.mean(lo):10.3f} {effect:9.3f} "
              f"{noise:9.3f} {ratio:13.2f} {st.median(stop[variant]):11.0f}")
    print("\neffect/noise >= 3 is a usable signal; < 1.5 is indistinguishable.")


if __name__ == "__main__":
    main()
