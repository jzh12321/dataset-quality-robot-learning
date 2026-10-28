#!/usr/bin/env python3
"""Train + roll out every subset, several seeds each, into one results table.

    python scripts/run_sweep.py --dry-run          # list the runs, do nothing
    python scripts/run_sweep.py                    # coffee + toast, 3 seeds
    python scripts/run_sweep.py --tasks all --seeds 5

Drives stages 05 and 06 over a grid of (subset x training seed) and appends one
row per run to results/scorer/sweep_results.csv -- the raw material for stage 08.

Why several seeds per subset: a single run gives one y per subset and no way to
tell a real effect from initialisation noise. With >=3 seeds the spread *within*
a subset is the noise floor that the spread *between* subsets has to beat. The
summary at the end prints both, so a null result is visible rather than inferred.

Resumable: runs whose row already exists in the CSV are skipped, so you can
interrupt and re-run.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Episode pool per task; a high/low contrast needs top-n and bottom-n to be
# disjoint, i.e. n <= pool/2. Dishes has only 110 episodes, so its n=100
# contrast subsets overlap by 90 and cannot separate -- excluded by default.
TASK_POOL = {
    "make a cup of coffee with the keurig machine": 250,
    "make a piece of toast with the oven": 210,
    "palce dishes in the dish rack": 110,
}
DEFAULT_TASKS = [
    "make a cup of coffee with the keurig machine",
    "make a piece of toast with the oven",
]
SHORT = {
    "make a cup of coffee with the keurig machine": "coffee",
    "make a piece of toast with the oven": "toast",
    "palce dishes in the dish rack": "dishes",
}

FIELDS = [
    "run_id", "task", "subset", "selection", "seed", "num_episodes",
    "train_loss", "val_loss", "val_position_l1_m", "stay_put_position_l1_m",
    "beats_stay_put_ratio", "eef_deviation_mean_m", "limit_violation_rate",
    "rollout_mode", "seconds",
]


def selection_of(name: str) -> str:
    for key in ("high_smoothness", "low_smoothness", "high_diversity",
                "low_diversity", "high_redundancy", "low_redundancy", "random"):
        if name.startswith(key):
            return key
    return "other"


def discover(tasks, subsets_dir: Path):
    found = []
    for task in tasks:
        for path in sorted((subsets_dir / task).glob("*.json")):
            found.append((task, path))
    return found


def existing_rows(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as f:
        return {row["run_id"] for row in csv.DictReader(f)}


def run(cmd: list[str]) -> tuple[bool, str]:
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0, result.stdout + result.stderr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="hf://datasets/lerobot/stanford_hydra_dataset")
    parser.add_argument("--subsets-dir", type=Path, default=ROOT / "data/subsets")
    parser.add_argument("--tasks", default="default",
                        choices=("default", "all"),
                        help="'default' = coffee + toast; 'all' adds dishes (weak contrast)")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--rollout-episodes", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--rollout-mode", default="closed_loop",
                        choices=("teacher_forced", "closed_loop"))
    parser.add_argument("--out-csv", type=Path, default=ROOT / "results/scorer/sweep_results.csv")
    parser.add_argument("--policies-dir", type=Path, default=ROOT / "results/policies")
    parser.add_argument("--rollouts-dir", type=Path, default=ROOT / "results/rollouts")
    parser.add_argument("--skip-rollout", action="store_true",
                        help="train only -- much faster, gives the offline y")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tasks = DEFAULT_TASKS if args.tasks == "default" else list(TASK_POOL)
    pairs = discover(tasks, args.subsets_dir)
    if not pairs:
        raise SystemExit(f"No subset JSON found under {args.subsets_dir} for {tasks}")

    jobs = [(task, path, seed) for task, path in pairs for seed in range(args.seeds)]
    done = existing_rows(args.out_csv)

    print(f"{len(pairs)} subsets x {args.seeds} seeds = {len(jobs)} runs "
          f"({len(done)} already in {args.out_csv.name})")
    for task in tasks:
        names = [p.stem for t, p in pairs if t == task]
        print(f"  {SHORT.get(task, task):8} pool={TASK_POOL.get(task,'?'):4} -> {len(names)} subsets: "
              f"{', '.join(sorted(names))}")

    if args.dry_run:
        print("\n--dry-run: nothing executed. Example of one run:")
        task, path, _ = jobs[0]
        print(f"  python scripts/05_train_policy.py --source {args.source} \\\n"
              f"      --subset \"{path.relative_to(ROOT)}\" --seed 0 --run-id "
              f"{SHORT.get(task,'t')}__{path.stem}__seed0")
        return

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out_csv.exists()
    handle = open(args.out_csv, "a", newline="")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    failures = []
    for index, (task, path, seed) in enumerate(jobs, 1):
        run_id = f"{SHORT.get(task, 'task')}__{path.stem}__seed{seed}"
        if run_id in done:
            print(f"[{index}/{len(jobs)}] {run_id}  (skip, already done)")
            continue

        print(f"[{index}/{len(jobs)}] {run_id}", flush=True)
        started = time.time()

        ok, output = run([
            sys.executable, str(ROOT / "scripts/05_train_policy.py"),
            "--source", args.source, "--subset", str(path), "--seed", str(seed),
            "--out", str(args.policies_dir), "--run-id", run_id,
        ])
        if not ok:
            print(f"    TRAIN FAILED\n{output[-800:]}")
            failures.append((run_id, "train"))
            continue

        run_dir = args.policies_dir / run_id
        config = json.loads((run_dir / "config.json").read_text())
        final = config.get("final", {})
        baseline = config.get("stay_put_baseline", {})

        deviation = limit_rate = ""
        if not args.skip_rollout:
            ok, output = run([
                sys.executable, str(ROOT / "scripts/06_rollout_policy.py"),
                "--run", str(run_dir), "--source", args.source,
                "--out", str(args.rollouts_dir), "--mode", args.rollout_mode,
                "--episodes", str(args.rollout_episodes),
                "--max-steps", str(args.max_steps), "--seed", str(seed),
            ])
            if ok:
                meta = json.loads(
                    (args.rollouts_dir / run_id / "rollout_metadata.json").read_text()
                )
                deviation = meta["aggregate"]["eef_deviation_mean_m"]
                limit_rate = meta["aggregate"]["limit_violation_rate"]
            else:
                print(f"    ROLLOUT FAILED\n{output[-800:]}")
                failures.append((run_id, "rollout"))

        val_l1 = final.get("val_position_l1_m")
        stay = baseline.get("position_l1_m")
        writer.writerow({
            "run_id": run_id, "task": SHORT.get(task, task), "subset": path.stem,
            "selection": selection_of(path.stem), "seed": seed,
            "num_episodes": config.get("config", {}).get("num_episodes")
                            or len(config.get("episode_ids", [])),
            "train_loss": final.get("train_loss"), "val_loss": final.get("val_loss"),
            "val_position_l1_m": val_l1, "stay_put_position_l1_m": stay,
            "beats_stay_put_ratio": (val_l1 / stay) if (val_l1 and stay) else "",
            "eef_deviation_mean_m": deviation, "limit_violation_rate": limit_rate,
            "rollout_mode": "" if args.skip_rollout else args.rollout_mode,
            "seconds": round(time.time() - started, 1),
        })
        handle.flush()
        print(f"    val_pos_L1={val_l1 if val_l1 is None else round(val_l1*1000,3)}mm"
              f"  dev={deviation if deviation == '' else round(deviation*1000,1)}mm"
              f"  ({time.time()-started:.0f}s)")

    handle.close()
    print(f"\nWrote {args.out_csv}")
    if failures:
        print(f"  {len(failures)} failures: {failures[:5]}")
    print("  summarise with: python scripts/analyze_sweep.py")


if __name__ == "__main__":
    main()
