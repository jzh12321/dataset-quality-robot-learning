"""Tests for loading HYDRA rows and assembling episode arrays."""

import numpy as np
import pandas as pd
import pytest

from src.data.hydra_loader import (
    build_episode_index,
    describe_action_space,
    episode_arrays,
    load_episodes,
)


@pytest.fixture
def frame_rows():
    return pd.DataFrame(
        {
            "episode_index": [1, 0, 1],
            "task_index": [2, 0, 2],
            "frame_index": [1, 0, 0],
            "timestamp": [0.1, 0.0, 0.0],
            "observation.state": [
                np.full(8, 1, dtype=np.float32),
                np.full(8, 2, dtype=np.float32),
                np.full(8, 0, dtype=np.float32),
            ],
            "action": [
                np.full(7, 1, dtype=np.float32),
                np.full(7, 2, dtype=np.float32),
                np.full(7, 0, dtype=np.float32),
            ],
        }
    )


def test_build_episode_index(frame_rows):
    index = build_episode_index(frame_rows)

    assert index.to_dict("records") == [
        {"episode_id": 0, "task_index": 0},
        {"episode_id": 1, "task_index": 2},
    ]


def test_episode_arrays_sort_frames_and_load_multiple(frame_rows):
    episode = episode_arrays(frame_rows, 1)
    loaded = load_episodes(frame_rows, [0, 1])

    assert episode["frame_index"].tolist() == [0, 1]
    assert episode["state"][:, 0].tolist() == [0.0, 1.0]
    assert [item["episode_id"] for item in loaded] == [0, 1]


def test_episode_arrays_reject_unknown_id(frame_rows):
    with pytest.raises(KeyError, match="Episode 3 was not found"):
        episode_arrays(frame_rows, 3)


def test_describe_action_space(frame_rows):
    summary = describe_action_space(frame_rows)

    assert summary["num_frames"] == 3
    assert summary["action_dim"] == 7
    assert summary["action_min"] == [0.0] * 7
    assert summary["action_max"] == [2.0] * 7
    assert summary["suggested_action_mode"] == "delta"