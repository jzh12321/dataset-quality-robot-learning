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


def load_frames(source):
    """Load all local HYDRA parquet rows into a DataFrame."""
    return HydraLoader(source).load_data()


def build_episode_index(frames):
    """Return one episode ID and task index per episode in ``frames``."""
    return (
        frames.groupby("episode_index", as_index=False, sort=True)
        .agg(task_index=("task_index", "first"))
        .rename(columns={"episode_index": "episode_id"})
    )


def episode_arrays(frames, episode_id):
    """Return one episode's state and action arrays from loaded parquet rows."""
    episode = frames[frames["episode_index"] == int(episode_id)].sort_values(
        "frame_index"
    )
    if episode.empty:
        raise KeyError(f"Episode {episode_id} was not found.")
    return {
        "episode_id": int(episode_id),
        "task_index": int(episode["task_index"].iloc[0]),
        "state": np.stack(episode["observation.state"].to_numpy()),
        "action": np.stack(episode["action"].to_numpy()),
        "timestamp": episode["timestamp"].to_numpy(),
        "frame_index": episode["frame_index"].to_numpy(),
    }


def load_episodes(frames, episode_ids):
    """Load multiple episodes from a previously loaded DataFrame."""
    return [episode_arrays(frames, episode_id) for episode_id in episode_ids]


def describe_action_space(frames):
    """Summarize recorded command dimensions and their observed ranges."""
    actions = np.stack(frames["action"].to_numpy())
    return {
        "num_frames": len(actions),
        "action_dim": actions.shape[1],
        "action_min": actions.min(axis=0).tolist(),
        "action_max": actions.max(axis=0).tolist(),
        "action_std": actions.std(axis=0).tolist(),
        "suggested_action_mode": "delta",
    }