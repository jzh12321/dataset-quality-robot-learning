"""Stage 03 -- generate experimental episode subsets."""

from pathlib import Path

import pandas as pd

from src.data.subset import HydraSubset


DATASET_PATH = Path("data/raw/stanford_hydra_dataset")
EPISODES_PATH = Path("data/processed/episodes.csv")
EPISODE_METRICS_PATH = Path(
    "results/characterization/episode_metrics/episode_metrics.csv"
)

OUTPUT_DIR = Path("data/subsets")

SUBSET_SIZE = 100
RANDOM_SEEDS = [0, 1]


def save_subset(
    subset,
    output_path,
):
    """Save one subset definition."""

    subset.save_definition(
        output_path
    )

    print(
        f"  Saved {output_path.name}"
    )


def main() -> None:
    """Generate experimental subsets for every task."""

    # ---------------------------------------------------------
    # Load Stage 01 and Stage 02 results.
    # ---------------------------------------------------------

    episodes_df = pd.read_csv(
        EPISODES_PATH
    )

    episode_metrics_df = pd.read_csv(
        EPISODE_METRICS_PATH
    )

    tasks = episodes_df["task"].unique()

    print(f"Found {len(tasks)} tasks.")

    # ---------------------------------------------------------
    # Generate subsets task by task.
    # ---------------------------------------------------------

    for task in tasks:

        print()
        print(f"Task: {task}")

        task_subset = HydraSubset(
            dataset_path=DATASET_PATH,
            episodes_csv=EPISODES_PATH,
            task=task,
        )

        print(
            f"Available episodes: {len(task_subset)}"
        )

        if len(task_subset) < SUBSET_SIZE:
            print(
                f"Skipping task because it has fewer "
                f"than {SUBSET_SIZE} episodes."
            )
            continue

        task_output_dir = (
            OUTPUT_DIR / task
        )

        task_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Get the episode-level metrics for this task.
        task_metrics = episode_metrics_df[
            episode_metrics_df["task"] == task
        ].copy()

        # -----------------------------------------------------
        # Random baseline subsets.
        # -----------------------------------------------------

        for seed in RANDOM_SEEDS:

            subset = task_subset.random_sample(
                n=SUBSET_SIZE,
                seed=seed,
                name=f"random_100_seed{seed}",
            )

            output_path = (
                task_output_dir
                / f"random_100_seed{seed}.json"
            )

            save_subset(
                subset,
                output_path,
            )

        # -----------------------------------------------------
        # Smoothness subsets.
        # -----------------------------------------------------

        smoothness_sorted = task_metrics.sort_values(
            "temporal_smoothness"
        )

        low_smoothness_ids = (
            smoothness_sorted
            .head(SUBSET_SIZE)["episode_id"]
            .tolist()
        )

        high_smoothness_ids = (
            smoothness_sorted
            .tail(SUBSET_SIZE)["episode_id"]
            .tolist()
        )

        low_smoothness = task_subset.select_episodes(
            low_smoothness_ids,
            name="low_smoothness_100",
        )

        high_smoothness = task_subset.select_episodes(
            high_smoothness_ids,
            name="high_smoothness_100",
        )

        save_subset(
            low_smoothness,
            task_output_dir
            / "low_smoothness_100.json",
        )

        save_subset(
            high_smoothness,
            task_output_dir
            / "high_smoothness_100.json",
        )

        # -----------------------------------------------------
        # Diversity subsets.
        # -----------------------------------------------------

        diversity_sorted = task_metrics.sort_values(
            "action_diversity"
        )

        low_diversity_ids = (
            diversity_sorted
            .head(SUBSET_SIZE)["episode_id"]
            .tolist()
        )

        high_diversity_ids = (
            diversity_sorted
            .tail(SUBSET_SIZE)["episode_id"]
            .tolist()
        )

        low_diversity = task_subset.select_episodes(
            low_diversity_ids,
            name="low_diversity_100",
        )

        high_diversity = task_subset.select_episodes(
            high_diversity_ids,
            name="high_diversity_100",
        )

        save_subset(
            low_diversity,
            task_output_dir
            / "low_diversity_100.json",
        )

        save_subset(
            high_diversity,
            task_output_dir
            / "high_diversity_100.json",
        )

    print()
    print("Stage 03 complete.")
    print(f"Subset definitions: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()