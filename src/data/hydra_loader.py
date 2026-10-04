"""Load the raw Stanford HYDRA dataset from disk."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


class HydraLoader:
    """Read Stanford HYDRA data without modifying the raw dataset."""

    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)

        # Read dataset-level metadata.
        with open(self.dataset_path / "meta" / "info.json", "r") as f:
            self.info = json.load(f)

        # Read the task mapping.
        self.tasks = pd.read_parquet(
            self.dataset_path / "meta" / "tasks.parquet"
        )

        # Find every parquet data shard.
        self.data_files = sorted(
            (self.dataset_path / "data").glob("chunk-*/file-*.parquet")
        )

        if not self.data_files:
            raise FileNotFoundError(
                f"No parquet files found in {self.dataset_path / 'data'}"
            )

        # The trajectory data is loaded only when needed.
        self._data = None

    def load_data(self):
        """Load all trajectory rows into one DataFrame."""

        # If the data has already been loaded, reuse it.
        if self._data is not None:
            return self._data

        frames = []

        for data_file in self.data_files:
            frames.append(pd.read_parquet(data_file))

        self._data = pd.concat(
            frames,
            ignore_index=True,
        )

        return self._data

    def get_task_name(self, task_index):
        """Convert a numeric task index into its task name."""

        matches = self.tasks[
            self.tasks["task_index"] == task_index
        ]

        if matches.empty:
            raise KeyError(f"Unknown task index: {task_index}")

        return matches.index[0]

    def load_episode(self, episode_id):
        """Load one episode as NumPy arrays."""

        # load_data() now loads the parquet only once.
        df = self.load_data()

        episode = df[
            df["episode_index"] == episode_id
        ].copy()

        if episode.empty:
            raise KeyError(
                f"Episode {episode_id} was not found."
            )

        episode = episode.sort_values("frame_index")

        return {
            "episode_id": int(episode_id),
            "task_index": int(
                episode["task_index"].iloc[0]
            ),
            "task": self.get_task_name(
                int(episode["task_index"].iloc[0])
            ),
            "state": np.stack(
                episode["observation.state"].to_numpy()
            ),
            "action": np.stack(
                episode["action"].to_numpy()
            ),
            "timestamp": episode["timestamp"].to_numpy(),
            "frame_index": episode["frame_index"].to_numpy(),
        }