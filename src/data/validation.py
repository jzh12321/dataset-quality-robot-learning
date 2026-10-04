"""Episode-level validation: which episodes are usable, and why not.

Intended responsibility
-----------------------
Given the raw dataset, decide per episode whether it can be used, and record
the reason when it cannot -- e.g. too few frames, missing or NaN
``action`` / ``observation.state`` rows, duplicate ``(episode_index,
frame_index)`` pairs, a missing video segment, or a length far outside the task
distribution.

Consumed by ``scripts/01_prepare_dataset.py``, which writes the accepted
episodes to ``data/processed/episodes.csv`` and the rejected ones, with their
reason, to ``data/processed/excluded_episodes.csv``. Exclusion is a recorded
decision, never an in-place edit of the raw data.


"""
"""Episode-level validation for the HYDRA dataset."""

import numpy as np


def validate_episode(episode, min_frames=10):
    """
    Check whether one episode is usable.

    Returns:
        None if the episode passes all checks.
        A string describing the reason if it should be excluded.
    """

    # Check that the episode has enough frames.
    if len(episode["frame_index"]) < min_frames:
        return f"too_few_frames (< {min_frames})"

    # Check for missing values in state.
    if not np.isfinite(episode["state"]).all():
        return "invalid_state_values"

    # Check for missing values in action.
    if not np.isfinite(episode["action"]).all():
        return "invalid_action_values"

    # Check for duplicate frame indices.
    frame_indices = episode["frame_index"]

    if len(np.unique(frame_indices)) != len(frame_indices):
        return "duplicate_frame_indices"

    # If we reach here, the episode passed.
    return None