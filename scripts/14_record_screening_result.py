"""Add/update a short policy-screening run in its separate results CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_RUNS = Path("results/policies")
DEFAULT_OUTPUT = Path("results/model_screening_results.csv")
FIELDS = (
    "run_id", "method", "reference_run_id", "subset_name", "model_seed",
    "epochs_configured", "epochs_completed", "best_epoch", "best_train_loss",
    "best_validation_loss", "best_position_l1_mm", "final_train_loss",
    "final_validation_loss", "validation_train_gap_at_best", "notes",
)
PLANNED_METHODS = {
    "baseline", "smaller_head", "color_jitter", "layernorm", "batchnorm",
    "no_dropout", "no_weight_decay", "image_96x128",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--method", required=True, help="e.g. baseline, smaller_head, color_jitter")
    parser.add_argument("--reference", default="screen10_baseline_seed0")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    run_dir = args.runs / args.run_id
    config_path, log_path = run_dir / "config.json", run_dir / "train_log.csv"
    if not config_path.is_file() or not log_path.is_file():
        raise SystemExit(f"Need completed Stage 05 artifacts under {run_dir}")
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    with log_path.open(newline="", encoding="utf-8-sig") as file:
        logs = list(csv.DictReader(file))
    if not logs:
        raise SystemExit(f"Training log is empty: {log_path}")

    best = next((row for row in logs if row.get("is_best", "").lower() in ("true", "1")), None)
    if best is None:
        best = min((row for row in logs if row.get("val_loss")), key=lambda r: float(r["val_loss"]))
    final = logs[-1]
    train_loss = float(best["train_loss"])
    val_loss = float(best["val_loss"])
    row = {
        "run_id": args.run_id,
        "method": args.method,
        "reference_run_id": args.reference,
        "subset_name": metadata.get("subset_name", ""),
        "model_seed": metadata.get("seed", ""),
        "epochs_configured": metadata.get("config", {}).get("epochs", ""),
        "epochs_completed": len(logs),
        "best_epoch": best.get("epoch", ""),
        "best_train_loss": train_loss,
        "best_validation_loss": val_loss,
        "best_position_l1_mm": float(best["val_position_l1_m"]) * 1000,
        "final_train_loss": final.get("train_loss", ""),
        "final_validation_loss": final.get("val_loss", ""),
        "validation_train_gap_at_best": val_loss - train_loss,
        "notes": "screening result; compare only with same subset, split, seed, and epoch cap",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.out.is_file():
        with args.out.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
    existing = next((i for i, old in enumerate(rows) if old.get("run_id") == args.run_id), None)
    if existing is None:
        rows.append(row)
    else:
        rows[existing].update(row)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recorded {args.run_id} -> {args.out}")
    print(f"Best epoch {best['epoch']}: train={train_loss:.6f}, val={val_loss:.6f}, "
          f"position L1={row['best_position_l1_mm']:.3f} mm")
    completed_methods = {old.get("method") for old in rows} & PLANNED_METHODS
    progress = len(completed_methods) / len(PLANNED_METHODS)
    print(f"Overall screening progress: {len(completed_methods)}/{len(PLANNED_METHODS)} "
          f"methods ({progress:.0%}); this counts completed runs, not epochs.")


if __name__ == "__main__":
    main()
