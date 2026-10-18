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
TARGETS = ("train_loss_at_best_epoch", "val_loss_at_best_epoch")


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


def build_dataset(input_path: Path) -> pd.DataFrame:
    """Return the completed, numeric feature/target table."""
    table = pd.read_csv(input_path)
    required = {
        "dataset_id", "run_id", "hidden_sizes",
        *(column for column in NUMERIC_FEATURES if column not in {
            "hidden_layer_1", "hidden_layer_2"
        }),
        *CATEGORICAL_FEATURES, *TARGETS,
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Results table is missing required columns: {missing}")

    for column in TARGETS:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    completed = table.dropna(subset=list(TARGETS)).copy()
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
    args = parser.parse_args()

    dataset = build_dataset(args.input)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.out, index=False)
    print(f"Built {len(dataset)} scorer rows -> {args.out}")
    print(f"Targets: {', '.join(TARGETS)}")
    print("Use subset-level or task-level held-out evaluation; related subsets overlap.")


if __name__ == "__main__":
    main()
