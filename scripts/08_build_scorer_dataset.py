"""Stage 08 -- build scorer rows from subset attributes and policy losses.

Reads completed rows from ``results/subset_experiment_results_template.csv``
and writes ``results/scorer/scorer_dataset.csv``. Each row contains numeric
pre-training features and two targets: training and validation loss at the
best-validation checkpoint. Rollout metrics, best epoch, and identifiers are
excluded from the features because they are known only after training or are
metadata rather than predictors.

The builder is deliberately cheap and can be run after each policy run. It
requires at least one row with both loss targets recorded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_INPUT = Path("results/subset_experiment_results_template.csv")
DEFAULT_OUTPUT = Path("results/scorer/scorer_dataset.csv")

# Feature columns known before training begins. Categorical fields are
# expanded to indicator columns below; the remaining values must be numeric.
NUMERIC_FEATURES = (
    "task_index",
    "num_episodes",
    "train_episode_count",
    "val_episode_count",
    "mean_temporal_smoothness",
    "mean_action_diversity",
    "trajectory_redundancy",
    "image_height",
    "image_width",
    "hidden_layer_1",
    "hidden_layer_2",
    "dropout",
    "epochs_configured",
    "batch_size",
    "learning_rate",
    "weight_decay",
)
CATEGORICAL_FEATURES = (
    "selection_method",
    "model_type",
    "input_modalities",
    "target_representation",
)
# Validation loss alone is a weak target: it is dominated by the rotation block
# of the delta-pose representation, which sits near a normalized MSE of 1.0
# (no better than predicting the mean), and it drifts upward over training while
# position error stays flat. `eef_deviation_mean_m` is the simulator-side
# distance -- what the policy actually does, in metres -- and stage 07 already
# computes it. Rows without a rollout keep NaN there rather than being dropped.
LOSS_TARGETS = ("train_loss_at_best_epoch", "val_loss_at_best_epoch")
DEVIATION_TARGET = "eef_deviation_mean_m"
TARGETS = (*LOSS_TARGETS, DEVIATION_TARGET)
DEFAULT_EVALUATIONS = Path("results/evaluations")


def _deviation_by_run(evaluations_dir: Path) -> dict[str, float]:
    """Read each stage-07 evaluation file and return run_id -> mean EEF deviation."""
    found: dict[str, float] = {}
    if not evaluations_dir.exists():
        return found
    for path in sorted(evaluations_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        value = payload.get("aggregate", {}).get(DEVIATION_TARGET)
        if value is None:
            episodes = payload.get("episode_metrics") or []
            values = [e[DEVIATION_TARGET] for e in episodes if DEVIATION_TARGET in e]
            value = sum(values) / len(values) if values else None
        if value is not None:
            found[payload.get("run_id", path.stem)] = float(value)
    return found


def _hidden_widths(value: object) -> tuple[float, float]:
    """Extract the first two hidden widths from CSV JSON-like text."""
    if pd.isna(value) or not str(value).strip():
        return float("nan"), float("nan")
    text = str(value).strip().strip("[]()")
    parts = [part.strip() for part in text.split(",") if part.strip()]
    try:
        widths = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"Could not parse hidden_sizes value {value!r}") from exc
    return (widths + [float("nan"), float("nan")])[:2]


def build_dataset(input_path: Path, evaluations_dir: Path | None = None) -> pd.DataFrame:
    """Return the completed, numeric feature/target table."""
    table = pd.read_csv(input_path)
    required = {
        "dataset_id", "run_id", "hidden_sizes",
        *(column for column in NUMERIC_FEATURES if column not in {
            "hidden_layer_1", "hidden_layer_2"
        }),
        *CATEGORICAL_FEATURES, *LOSS_TARGETS,
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Results table is missing required columns: {missing}")

    # Join the simulator-side distance from stage 07's output.
    deviations = _deviation_by_run(evaluations_dir or DEFAULT_EVALUATIONS)
    table[DEVIATION_TARGET] = table["run_id"].map(deviations)

    for column in TARGETS:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    # Only the losses are required; a run without a rollout still contributes a
    # row, with its deviation left empty.
    completed = table.dropna(subset=list(LOSS_TARGETS)).copy()
    if completed.empty:
        raise ValueError(
            f"No completed policy runs in {input_path}. Record both "
            "train_loss_at_best_epoch and val_loss_at_best_epoch first."
        )

    widths = completed["hidden_sizes"].map(_hidden_widths)
    completed[["hidden_layer_1", "hidden_layer_2"]] = pd.DataFrame(
        widths.tolist(), index=completed.index
    )

    features = completed[list(NUMERIC_FEATURES)].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    if features.isna().any().any():
        bad_columns = features.columns[features.isna().any()].tolist()
        raise ValueError(
            "Completed rows have missing/non-numeric input features in "
            f"{bad_columns}; fill these before building the scorer dataset."
        )

    categories = completed[list(CATEGORICAL_FEATURES)].fillna("unknown").astype(str)
    categories = pd.get_dummies(categories, prefix=CATEGORICAL_FEATURES, dtype=int)
    targets = completed[list(TARGETS)].astype(float)

    output = pd.concat(
        [completed[["run_id", "dataset_id"]].reset_index(drop=True),
         features.reset_index(drop=True), categories.reset_index(drop=True),
         targets.reset_index(drop=True)],
        axis=1,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evaluations", type=Path, default=DEFAULT_EVALUATIONS,
                        help="stage 07 output directory")
    args = parser.parse_args()

    dataset = build_dataset(args.input, args.evaluations)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.out, index=False)
    print(f"Built {len(dataset)} scorer rows -> {args.out}")
    print(f"Targets: {', '.join(TARGETS)}")
    have = int(dataset[DEVIATION_TARGET].notna().sum())
    print(f"  {have}/{len(dataset)} rows carry {DEVIATION_TARGET}"
          + ("" if have else "  -- run stage 07 first"))
    print("Use subset-level or task-level held-out evaluation; related subsets overlap.")


if __name__ == "__main__":
    main()
