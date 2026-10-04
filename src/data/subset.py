"""Tools for selecting and loading HYDRA episode subsets."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.data.hydra_loader import HydraLoader
from src.metrics import (
    temporal_smoothness,
    action_diversity,
    trajectory_redundancy,
)


class HydraSubset:
    """
    A collection of HYDRA episodes.

    A subset contains only episode IDs and metadata.
    Raw episode data is never copied or modified.
    """

    def __init__(
        self,
        dataset_path,
        episodes_csv,
        task=None,
        episode_ids=None,
        name="subset",
    ):
        # --------------------------------------------------
        # Basic information
        # --------------------------------------------------

        self.dataset_path = Path(dataset_path)
        self.episodes_csv = Path(episodes_csv)

        self.name = name
        self.task = task

        # --------------------------------------------------
        # Load the Stage 01 episode index
        # --------------------------------------------------

        self.master_index = pd.read_csv(
            self.episodes_csv
        )

        df = self.master_index.copy()

        # Select one task if requested.
        if task is not None:
            df = df[df["task"] == task]

        # Select specific episodes if requested.
        if episode_ids is not None:
            df = df[
                df["episode_id"].isin(episode_ids)
            ]

        self.index = df.reset_index(drop=True)

        self.episode_ids = (
            self.index["episode_id"]
            .astype(int)
            .tolist()
        )

        # --------------------------------------------------
        # Raw-data loader
        # --------------------------------------------------

        self.loader = HydraLoader(
            self.dataset_path
        )

        # Loaded episodes are cached here.
        self.episodes = {}

        # Dataset-level metrics.
        self.metrics = {}

    # ==================================================
    # Basic Python behavior
    # ==================================================

    def __len__(self):
        return len(self.episode_ids)

    def __repr__(self):
        return (
            f"HydraSubset("
            f"name='{self.name}', "
            f"task='{self.task}', "
            f"episodes={len(self)})"
        )

    # ==================================================
    # Episode loading
    # ==================================================

    def load_episode(self, episode_id):
        """
        Load one episode using the shared HydraLoader.
        """

        episode_id = int(episode_id)

        # Reuse an already-loaded episode.
        if episode_id in self.episodes:
            return self.episodes[episode_id]

        # HydraLoader handles the raw dataset layout.
        episode = self.loader.load_episode(
            episode_id
        )

        self.episodes[episode_id] = episode

        return episode

    # ==================================================
    # Load entire subset
    # ==================================================

    def load(self):
        """Load every episode in this subset."""

        for episode_id in self.episode_ids:
            self.load_episode(episode_id)

        return self

    # ==================================================
    # Access
    # ==================================================

    def get_episode(self, episode_id):
        """Return one episode, loading it if necessary."""

        return self.load_episode(episode_id)

    def get_actions(self, episode_id):
        """Return the action trajectory for one episode."""

        return self.get_episode(
            episode_id
        )["action"]

    def get_states(self, episode_id):
        """Return the state trajectory for one episode."""

        return self.get_episode(
            episode_id
        )["state"]

    # ==================================================
    # SUBSET CONSTRUCTION
    # ==================================================

    def random_sample(
        self,
        n,
        seed=0,
        name=None,
    ):
        """
        Return a new subset containing n randomly
        selected episodes.
        """

        if n > len(self):
            raise ValueError(
                f"Requested {n} episodes, "
                f"but subset only contains {len(self)}."
            )

        sampled = self.index.sample(
            n=n,
            random_state=seed,
        )

        if name is None:
            name = (
                f"{self.name}_random"
                f"_n{n}_seed{seed}"
            )

        return HydraSubset(
            dataset_path=self.dataset_path,
            episodes_csv=self.episodes_csv,
            task=self.task,
            episode_ids=sampled[
                "episode_id"
            ].tolist(),
            name=name,
        )

    def select_episodes(
        self,
        episode_ids,
        name="custom_subset",
    ):
        """
        Create a new subset from explicit episode IDs.
        """

        return HydraSubset(
            dataset_path=self.dataset_path,
            episodes_csv=self.episodes_csv,
            task=self.task,
            episode_ids=episode_ids,
            name=name,
        )

    # ==================================================
    # METRICS
    # ==================================================

    def compute_smoothness(self):
        """
        Compute the authoritative temporal smoothness
        metric from src/metrics/.
        """

        values = {}

        for episode_id in self.episode_ids:
            actions = self.get_actions(
                episode_id
            )

            values[episode_id] = (
                temporal_smoothness(actions)
            )

        valid_values = np.array(
            list(values.values()),
            dtype=float,
        )

        valid_values = valid_values[
            np.isfinite(valid_values)
        ]

        if len(valid_values) == 0:
            mean = np.nan
            std = np.nan
            median = np.nan
        else:
            mean = float(
                np.mean(valid_values)
            )
            std = float(
                np.std(valid_values)
            )
            median = float(
                np.median(valid_values)
            )

        result = {
            "mean": mean,
            "std": std,
            "median": median,
            "per_episode": values,
        }

        self.metrics[
            "temporal_smoothness"
        ] = result

        return result

    def compute_action_diversity(self):
        """
        Compute the authoritative action diversity
        metric from src/metrics/.
        """

        values = []

        for episode_id in self.episode_ids:
            actions = self.get_actions(
                episode_id
            )

            values.append(
                action_diversity(actions)
            )

        if not values:
            result = {
                "value": np.nan
            }
        else:
            result = {
                "value": float(np.mean(values))
            }

        self.metrics[
            "action_diversity"
        ] = result

        return result

        self.metrics[
            "action_diversity"
        ] = result

        return result

    def compute_trajectory_redundancy(self):
        """
        Compute the authoritative trajectory redundancy
        metric from src/metrics/.
        """

        episode_actions = []

        for episode_id in self.episode_ids:
            episode_actions.append(
                self.get_actions(episode_id)
            )

        redundancy = trajectory_redundancy(
            episode_actions
        )

        result = {
            "value": redundancy
        }

        self.metrics[
            "trajectory_redundancy"
        ] = result

        return result

    # ==================================================
    # COMPUTE EVERYTHING
    # ==================================================

    def compute_metrics(self):
        """Run all dataset-quality metrics."""

        print(
            f"Computing metrics for "
            f"{self.name} "
            f"({len(self)} episodes)..."
        )

        self.compute_smoothness()
        self.compute_action_diversity()
        self.compute_trajectory_redundancy()

        return self.metrics

    # ==================================================
    # SUMMARY
    # ==================================================

    def summary(self):
        """Return basic information about the subset."""

        lengths = self.index[
            "num_frames"
        ].to_numpy()

        if len(lengths) == 0:
            mean_length = np.nan
            median_length = np.nan
            total_frames = 0
        else:
            mean_length = float(
                lengths.mean()
            )
            median_length = float(
                np.median(lengths)
            )
            total_frames = int(
                lengths.sum()
            )

        return {
            "name": self.name,
            "task": self.task,
            "num_episodes": len(self),
            "num_frames": total_frames,
            "mean_episode_length": mean_length,
            "median_episode_length": median_length,
        }

    # ==================================================
    # SAVE SUBSET DEFINITION
    # ==================================================

    def save_definition(self, path):
        """
        Save enough information to reproduce the
        exact subset.
        """

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        definition = {
            "name": self.name,
            "task": self.task,
            "num_episodes": len(self),
            "episode_ids": self.episode_ids,
        }

        with open(
            path,
            "w",
        ) as f:
            json.dump(
                definition,
                f,
                indent=2,
            )

    # ==================================================
    # SAVE METRICS
    # ==================================================

    def save_metrics(self, path):
        """Save subset summary and metrics as JSON."""

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.metrics:
            self.compute_metrics()

        output = {
            "subset": self.summary(),
            "metrics": self.metrics,
        }

        with open(
            path,
            "w",
        ) as f:
            json.dump(
                output,
                f,
                indent=2,
            )