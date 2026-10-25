"""Stage 11 -- summarize completed subset policy runs without retraining.

Reads the recorded experiment CSV and writes a Markdown summary. Incomplete
rows are omitted from comparisons; a small number of runs is described as
preliminary evidence, not as a statistical conclusion.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_INPUT = Path("results/subset_experiment_results_template.csv")
DEFAULT_OUTPUT = Path("results/subset_experiment_analysis.md")


def build_report(results_path: Path) -> str:
    table = pd.read_csv(results_path)
    required = {
        "run_id", "dataset_id", "model_type", "num_episodes",
        "mean_temporal_smoothness", "mean_action_diversity",
        "trajectory_redundancy", "train_loss_at_best_epoch",
        "val_loss_at_best_epoch", "best_validation_position_l1_mm",
        "stay_put_position_l1_mm", "eef_deviation_mean_mm",
        "eef_deviation_final_mm", "joint_limit_violation_rate",
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Results CSV is missing columns: {missing}")

    completed = table.dropna(subset=["train_loss_at_best_epoch", "val_loss_at_best_epoch"]).copy()
    for col in ("num_episodes", "mean_temporal_smoothness", "mean_action_diversity",
                "trajectory_redundancy", "train_loss_at_best_epoch", "val_loss_at_best_epoch",
                "best_validation_position_l1_mm", "stay_put_position_l1_mm",
                "eef_deviation_mean_mm", "eef_deviation_final_mm",
                "joint_limit_violation_rate"):
        completed[col] = pd.to_numeric(completed[col], errors="coerce")

    vision50 = completed[
        (completed["model_type"] == "vision") & (completed["num_episodes"] == 50)
    ].copy()
    if not vision50.empty:
        vision50 = vision50.sort_values("dataset_id")

    lines = [
        "# Subset experiment analysis",
        "",
        f"Source: `{results_path.as_posix()}`.",
        "Only completed rows are included. All comparisons below are descriptive;",
        "they are not statistically powered and do not establish causation.",
        "",
        f"Completed recorded policy runs: **{len(completed)}**.",
        f"Completed vision runs with 50 episodes: **{len(vision50)}**.",
        "",
        "## Completed 50-episode vision runs",
        "",
        "| Run | Smoothness (lower=smoother) | Diversity | Train loss | Val loss | Val position L1 (mm) | Stay-put (mm) | Rollout mean EEF deviation (mm) | Final deviation (mm) | Limit violations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in vision50.iterrows():
        def fmt(column: str, digits: int = 3) -> str:
            value = row[column]
            return "—" if pd.isna(value) else f"{value:.{digits}f}"

        lines.append(
            f"| {row['run_id']} | {fmt('mean_temporal_smoothness', 5)} | "
            f"{fmt('mean_action_diversity', 5)} | {fmt('train_loss_at_best_epoch')} | "
            f"{fmt('val_loss_at_best_epoch')} | {fmt('best_validation_position_l1_mm', 2)} | "
            f"{fmt('stay_put_position_l1_mm', 2)} | {fmt('eef_deviation_mean_mm', 1)} | "
            f"{fmt('eef_deviation_final_mm', 1)} | {fmt('joint_limit_violation_rate', 3)} |"
        )

    lines += ["", "## Preliminary interpretation", ""]
    if len(vision50) >= 2:
        diverse = vision50[vision50["dataset_id"].str.contains("smooth_diverse", na=False)]
        lowdiv = vision50[vision50["dataset_id"].str.contains("smooth_lowdiv", na=False)]
        if not diverse.empty and not lowdiv.empty:
            a, b = diverse.iloc[0], lowdiv.iloc[0]
            delta = b["val_loss_at_best_epoch"] - a["val_loss_at_best_epoch"]
            if delta < 0:
                sentence = f"The smooth/low-diversity subset had validation loss lower by {abs(delta):.3f} than the smooth/diverse subset."
            else:
                sentence = f"The smooth/diverse subset had validation loss lower by {delta:.3f} than the smooth/low-diversity subset."
            lines.append(sentence)
            lines.append(
                "This is one comparison with a single model seed. The subsets have similar measured smoothness "
                "but differ only modestly in diversity, so it is a pilot observation rather than evidence that "
                "lower diversity generally improves behavior cloning."
            )
        mean_rollout = vision50["eef_deviation_mean_mm"].dropna().mean()
        if pd.notna(mean_rollout):
            lines.append(
                f"Across these runs, mean teacher-forced EEF deviation was {mean_rollout:.1f} mm. "
                "This metric measures tracking drift against recorded poses; it does not measure task completion."
            )
    else:
        lines.append("Fewer than two completed 50-episode vision runs are available for a subset comparison.")

    planned = {"coffee_smooth_diverse_n50", "coffee_smooth_lowdiv_n50",
               "coffee_rough_diverse_n50", "coffee_rough_lowdiv_n50",
               "coffee_random_n50_seed0", "coffee_random_n50_seed1"}
    completed_ids = set(completed["dataset_id"].dropna().astype(str))
    remaining = sorted(planned - completed_ids)

    lines += [
        "",
        "## Scope and remaining work",
        "",
        f"- The {len(vision50)} completed vision runs use the same architecture/settings and a 40/10 split rule. Their configured seed was 0, but older code seeded after model construction, so initial weights were not reliably matched.",
        f"- Completed planned subsets: {len(completed_ids & planned)} of {len(planned)}. Remaining: "
        + (", ".join(remaining) if remaining else "none") + ".",
        "- The 100-episode numeric MLP pilot and 30-episode pilots use different inputs, model settings, and training budgets; do not combine them with the vision comparison.",
        f"- The scorer dataset has {len(vision50)} compatible vision rows. This is too small for meaningful scorer training or held-out evaluation.",
        "- The teacher-forced rollouts show substantial cumulative drift. A valid task-success evaluation needs a visually observed closed-loop environment and a task completion metric.",
        "- This report is generated from saved artifacts; it does not start training or rollout jobs.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = build_report(args.input)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote completed-run analysis -> {args.out}")


if __name__ == "__main__":
    main()
