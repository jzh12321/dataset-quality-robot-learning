"""Stage 01 -- validate the raw dataset and write the processed episode index.

Reads   : data/raw/stanford_hydra_dataset/  (read-only, never modified)
Writes  : data/processed/episodes.csv
          data/processed/tasks.csv
          data/processed/excluded_episodes.csv

The episode is the atomic unit for the whole project, so this script fixes the
episode vocabulary everything else refers to. episodes.csv holds raw metadata
only -- episode_id, task, frame count, fps, source file -- and no derived
metrics; those belong in results/characterization/ (stage 02).

Excluded episodes are recorded with a reason rather than deleted, so the
exclusion set is reviewable and reproducible.

Uses: src.data.hydra_loader, src.data.validation
"""


"""Stage 01 -- validate the raw dataset and write the processed episode index."""

from pathlib import Path

import pandas as pd

from src.data.hydra_loader import HydraLoader
from src.data.validation import validate_episode


DATASET_PATH = Path("data/raw/stanford_hydra_dataset")
OUTPUT_DIR = Path("data/processed")


def main() -> None:
    """Validate every episode and create the processed dataset index."""

    # Load the raw dataset.
    loader = HydraLoader(DATASET_PATH)

    # Create the output directory if it does not exist.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load all trajectory rows once.
    data = loader.load_data()

    accepted = []
    excluded = []

    # Find every episode in the dataset.
    episode_ids = sorted(data["episode_index"].unique())

    print(f"Found {len(episode_ids)} episodes.")

    # Validate each episode.
    for episode_id in episode_ids:

        episode_df = data[
            data["episode_index"] == episode_id
        ].sort_values("frame_index")

        # Convert the episode into the format expected by validation.py.
        episode = {
            "episode_id": int(episode_id),
            "state": __import__("numpy").stack(
                episode_df["observation.state"].to_numpy()
            ),
            "action": __import__("numpy").stack(
                episode_df["action"].to_numpy()
            ),
            "frame_index": episode_df["frame_index"].to_numpy(),
        }

        reason = validate_episode(episode)

        task_index = int(episode_df["task_index"].iloc[0])
        task = loader.get_task_name(task_index)
        frame_count = len(episode_df)

        if reason is None:
            accepted.append(
                {
                    "episode_id": int(episode_id),
                    "task_index": task_index,
                    "task": task,
                    "num_frames": frame_count,
                    "fps": loader.info["fps"],
                }
            )
        else:
            excluded.append(
                {
                    "episode_id": int(episode_id),
                    "task_index": task_index,
                    "task": task,
                    "num_frames": frame_count,
                    "reason": reason,
                }
            )

    # Convert the results into DataFrames.
    episodes_df = pd.DataFrame(accepted)
    excluded_df = pd.DataFrame(excluded)

    # Create a simple task table.
    tasks_df = loader.tasks.reset_index()
    tasks_df = tasks_df.rename(columns={"index": "task"})

    # Save the results.
    episodes_df.to_csv(
        OUTPUT_DIR / "episodes.csv",
        index=False,
    )

    tasks_df.to_csv(
        OUTPUT_DIR / "tasks.csv",
        index=False,
    )

    excluded_df.to_csv(
        OUTPUT_DIR / "excluded_episodes.csv",
        index=False,
    )

    print(f"Accepted episodes: {len(episodes_df)}")
    print(f"Excluded episodes: {len(excluded_df)}")
    print(f"Saved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()