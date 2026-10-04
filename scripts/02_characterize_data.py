"""Stage 02 -- characterize episodes and tasks."""

from pathlib import Path

import pandas as pd

from src.data.hydra_loader import HydraLoader
from src.metrics import (
    temporal_smoothness,
    action_diversity,
    trajectory_redundancy,
)


DATASET_PATH = Path("data/raw/stanford_hydra_dataset")
EPISODES_PATH = Path("data/processed/episodes.csv")

OUTPUT_DIR = Path("results/characterization")
EPISODE_OUTPUT_DIR = OUTPUT_DIR / "episode_metrics"
TASK_OUTPUT_DIR = OUTPUT_DIR / "task_metrics"


def main() -> None:
    """Calculate characterization metrics for all accepted episodes."""

    # Load the dataset and the Stage 01 episode index.
    loader = HydraLoader(DATASET_PATH)
    episodes_df = pd.read_csv(EPISODES_PATH)

    # Create output directories.
    EPISODE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TASK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    episode_results = []

    # ---------------------------------------------------------
    # Calculate per-episode metrics.
    # ---------------------------------------------------------

    for _, row in episodes_df.iterrows():

        episode_id = int(row["episode_id"])

        episode = loader.load_episode(episode_id)

        # Temporal smoothness uses consecutive action vectors.
        smoothness = temporal_smoothness(
            episode["action"]
        )

        # Action diversity uses the variance of action dimensions.
        diversity = action_diversity(
            episode["action"]
        )

        result = {
            "episode_id": episode_id,
            "task_index": episode["task_index"],
            "task": episode["task"],
            "num_frames": len(episode["frame_index"]),
            "temporal_smoothness": smoothness,
            "action_diversity": diversity,
        }

        episode_results.append(result)

        print(
            f"Episode {episode_id}: "
            f"smoothness={smoothness:.6f}, "
            f"diversity={diversity:.6f}"
        )

    # Convert episode results into a DataFrame.
    episode_metrics_df = pd.DataFrame(episode_results)

    # Save all episode-level metrics.
    episode_metrics_df.to_csv(
        EPISODE_OUTPUT_DIR / "episode_metrics.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Calculate task-level metrics.
    # ---------------------------------------------------------

    task_results = []

    for task, task_group in episode_metrics_df.groupby("task"):

        episode_ids = task_group["episode_id"].tolist()

        episode_vectors = []

        for episode_id in episode_ids:
            episode = loader.load_episode(int(episode_id))

            episode_vectors.append(
                episode["action"]
            )

        redundancy = trajectory_redundancy(
            episode_vectors
        )

        task_results.append(
            {
                "task": task,
                "num_episodes": len(episode_ids),
                "mean_temporal_smoothness": task_group[
                    "temporal_smoothness"
                ].mean(),
                "mean_action_diversity": task_group[
                    "action_diversity"
                ].mean(),
                "trajectory_redundancy": redundancy,
            }
        )

    task_metrics_df = pd.DataFrame(task_results)

    # Save task-level metrics.
    task_metrics_df.to_csv(
        TASK_OUTPUT_DIR / "task_metrics.csv",
        index=False,
    )

    print()
    print("Stage 02 complete.")
    print(f"Episode metrics: {EPISODE_OUTPUT_DIR}")
    print(f"Task metrics: {TASK_OUTPUT_DIR}")


if __name__ == "__main__":
    main()