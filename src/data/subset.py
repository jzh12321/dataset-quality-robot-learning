"""Subsets of HYDRA episodes: selection, lazy loading, and definition files.

Moved here from the repo-root ``construct_subset.py``; behavior is unchanged.

A subset is *only* a list of episode IDs plus the metadata needed to reproduce
that list (task, selection method, seed). Raw episodes are read straight from
``data/raw/`` on demand and never copied, so the same subset definition can be
handed to characterization code and to policy training.

Two known follow-ups, deliberately left as-is so this move stays behavior-
preserving:

* ``load_episode`` hardcodes ``data/chunk-000/file-000.parquet``. Real LeRobot
  v3.0 datasets are sharded across several parquet files (HYDRA included) --
  see the Step 0 notes in ``notebooks/EDA.py`` -- so this needs to walk all
  shards before it can load every episode.
* ``compute_smoothness`` / ``compute_action_diversity`` /
  ``compute_trajectory_redundancy`` below are *different formulas* from the
  same-named functions in ``src/metrics/`` (e.g. mean per-dimension std here vs
  mean per-dimension variance there; nearest-neighbour feature distance here vs
  mean pairwise cosine similarity there). Pick one definition per metric before
  any of these numbers become scorer features.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


class HydraSubset:
    """
    A collection of HYDRA episodes.

    Responsibilities:
        1. Select episodes
        2. Load state/action data for those episodes
        3. Compute dataset-quality metrics
        4. Save/load subset definitions

    Raw HYDRA data is never modified.
    
    How we want to use it: 
    subset = HydraSubset(...)

    subset.compute_metrics()

    subset.visualize()

    subset.save()

    policy.train(subset)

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
        # Load master episode index
        # --------------------------------------------------

        self.master_index = pd.read_csv(self.episodes_csv)

        df = self.master_index.copy()

        # Select task
        if task is not None:
            df = df[df["task_name"] == task]

        # Select specific episodes
        if episode_ids is not None:
            df = df[df["episode_id"].isin(episode_ids)]

        self.index = df.reset_index(drop=True)

        self.episode_ids = self.index["episode_id"].tolist()

        # --------------------------------------------------
        # Data containers
        # --------------------------------------------------

        self.episodes = {}

        # Dataset-level metrics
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
        Load one episode from the original HYDRA parquet.

        Returns
        -------
        dict
            {
                "state": np.ndarray (T, 8),
                "action": np.ndarray (T, 7),
                "timestamp": np.ndarray (T,),
                "frame_index": np.ndarray (T,)
            }

        NOTE:
        The exact column names may need to be changed to match
        the downloaded HYDRA/LeRobot version.
        """

        # Example: one parquet file.
        # Later this can be changed to support multiple chunks.
        parquet_path = (
            self.dataset_path
            / "data"
            / "chunk-000"
            / "file-000.parquet"
        )

        df = pd.read_parquet(parquet_path)

        episode_df = df[
            df["episode_index"] == episode_id
        ].copy()

        if len(episode_df) == 0:
            raise ValueError(
                f"Episode {episode_id} not found."
            )

        # Make sure temporal order is correct
        if "frame_index" in episode_df.columns:
            episode_df = episode_df.sort_values(
                "frame_index"
            )

        state = np.stack(
            episode_df["observation.state"].values
        )

        action = np.stack(
            episode_df["action"].values
        )

        # Optional fields
        if "timestamp" in episode_df.columns:
            timestamp = episode_df[
                "timestamp"
            ].to_numpy()
        else:
            timestamp = None

        if "frame_index" in episode_df.columns:
            frame_index = episode_df[
                "frame_index"
            ].to_numpy()
        else:
            frame_index = np.arange(len(episode_df))

        return {
            "episode_id": episode_id,
            "state": state,
            "action": action,
            "timestamp": timestamp,
            "frame_index": frame_index,
        }

    # ==================================================
    # Load entire subset
    # ==================================================

    def load(self):
        """
        Load every episode in this subset.

        Data is stored as:

            self.episodes[episode_id]

        Episodes are kept separately because trajectory
        lengths can differ.
        """

        self.episodes = {}

        for episode_id in self.episode_ids:

            episode = self.load_episode(
                episode_id
            )

            self.episodes[episode_id] = episode

        return self

    # ==================================================
    # Access
    # ==================================================

    def get_episode(self, episode_id):

        if episode_id not in self.episodes:
            self.episodes[episode_id] = (
                self.load_episode(episode_id)
            )

        return self.episodes[episode_id]

    def get_actions(self, episode_id):

        return self.get_episode(
            episode_id
        )["action"]

    def get_states(self, episode_id):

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
        Return a new HydraSubset containing
        n randomly selected episodes.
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
    # TEMPORAL SMOOTHNESS
    # ==================================================

    def episode_smoothness(self, episode_id):
        """
        Mean change in action between consecutive timesteps.

        Lower value = smoother actions.

        smoothness =
            mean(||a[t+1] - a[t]||)
        """

        actions = self.get_actions(
            episode_id
        )

        if len(actions) < 2:
            return np.nan

        delta = np.diff(
            actions,
            axis=0,
        )

        magnitude = np.linalg.norm(
            delta,
            axis=1,
        )

        return float(
            np.mean(magnitude)
        )

    def compute_smoothness(self):
        """
        Compute smoothness for every episode
        and summarize the subset.
        """

        values = {}

        for episode_id in self.episode_ids:

            values[episode_id] = (
                self.episode_smoothness(
                    episode_id
                )
            )

        valid_values = np.array(
            list(values.values()),
            dtype=float,
        )

        valid_values = valid_values[
            ~np.isnan(valid_values)
        ]

        result = {
            "mean": float(
                np.mean(valid_values)
            ),
            "std": float(
                np.std(valid_values)
            ),
            "median": float(
                np.median(valid_values)
            ),
            "per_episode": values,
        }

        self.metrics[
            "temporal_smoothness"
        ] = result

        return result

    # ==================================================
    # ACTION DIVERSITY
    # ==================================================

    def compute_action_diversity(self):
        """
        Simple baseline diversity metric.

        Measures the average standard deviation
        across action dimensions.

        This can later be replaced with your actual
        diversity metric.
        """

        actions = []

        for episode_id in self.episode_ids:

            episode_actions = self.get_actions(
                episode_id
            )

            actions.append(
                episode_actions
            )

        all_actions = np.concatenate(
            actions,
            axis=0,
        )

        std_per_dimension = np.std(
            all_actions,
            axis=0,
        )

        diversity = float(
            np.mean(std_per_dimension)
        )

        result = {
            "value": diversity,
            "std_per_action_dimension":
                std_per_dimension.tolist(),
        }

        self.metrics[
            "action_diversity"
        ] = result

        return result

    # ==================================================
    # TRAJECTORY REDUNDANCY
    # ==================================================

    def _trajectory_feature(self, episode_id):
        """
        Convert a variable-length trajectory into
        a fixed-dimensional representation.

        This is intentionally simple.

        Replace this with Jake's actual trajectory
        representation later.
        """

        actions = self.get_actions(
            episode_id
        )

        mean_action = np.mean(
            actions,
            axis=0,
        )

        std_action = np.std(
            actions,
            axis=0,
        )

        return np.concatenate([
            mean_action,
            std_action,
        ])

    def compute_trajectory_redundancy(self):
        """
        Simple nearest-neighbor trajectory redundancy.

        For every trajectory:
            1. Build trajectory feature
            2. Find nearest other trajectory
            3. Measure distance

        Smaller NN distance = more redundancy.

        This is only a template. Replace with your
        actual redundancy metric if already implemented.
        """

        if len(self) < 2:
            return {
                "value": np.nan
            }

        features = []

        for episode_id in self.episode_ids:

            feature = (
                self._trajectory_feature(
                    episode_id
                )
            )

            features.append(feature)

        features = np.stack(
            features
        )

        # Pairwise Euclidean distance
        differences = (
            features[:, None, :]
            - features[None, :, :]
        )

        distances = np.linalg.norm(
            differences,
            axis=2,
        )

        # Ignore self-distance
        np.fill_diagonal(
            distances,
            np.inf,
        )

        nearest_neighbor_distance = (
            np.min(
                distances,
                axis=1,
            )
        )

        # Smaller distance means more redundant.
        mean_nn_distance = float(
            np.mean(
                nearest_neighbor_distance
            )
        )

        result = {
            "mean_nearest_neighbor_distance":
                mean_nn_distance,

            "per_episode_nn_distance":
                {
                    episode_id: float(distance)
                    for episode_id, distance
                    in zip(
                        self.episode_ids,
                        nearest_neighbor_distance,
                    )
                },
        }

        self.metrics[
            "trajectory_redundancy"
        ] = result

        return result

    # ==================================================
    # COMPUTE EVERYTHING
    # ==================================================

    def compute_metrics(self):
        """
        Run all dataset-quality metrics.
        """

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

        lengths = self.index[
            "num_frames"
        ].to_numpy()

        return {
            "name": self.name,
            "task": self.task,
            "num_episodes": len(self),
            "num_frames": int(
                lengths.sum()
            ),
            "mean_episode_length": float(
                lengths.mean()
            ),
            "median_episode_length": float(
                np.median(lengths)
            ),
        }

    # ==================================================
    # SAVE SUBSET DEFINITION
    # ==================================================

    def save_definition(self, path):
        """
        Save enough information to reproduce
        this exact subset.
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
            "episode_ids":
                self.episode_ids,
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

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Make sure metrics exist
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