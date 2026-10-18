#!/usr/bin/env python3
"""Plot training and validation loss from a stage 05 policy run.

Usage:
    python scripts/plot_policy_loss.py results/policies/<run_id>
    python scripts/plot_policy_loss.py results/policies/<run_id>/train_log.csv --out loss.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run directory or its train_log.csv")
    parser.add_argument("--out", type=Path, help="output image (defaults to loss_curve.png in run directory)")
    args = parser.parse_args()

    log_path = args.run / "train_log.csv" if args.run.is_dir() else args.run
    if not log_path.is_file():
        parser.error(f"training log not found: {log_path}")

    with log_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        parser.error(f"training log is empty: {log_path}")

    epochs = [int(row["epoch"]) for row in rows]
    out_path = args.out or log_path.parent / "loss_curve.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [float(row["train_loss"]) for row in rows], label="Training loss")
    if rows[0].get("val_loss"):
        ax.plot(epochs, [float(row["val_loss"]) for row in rows], label="Validation loss")
    ax.set(title="Behavior cloning loss", xlabel="Epoch", ylabel="Loss (MSE)" )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved loss curve -> {out_path}")


if __name__ == "__main__":
    main()
