"""Temporal smoothness of a trajectory.

One of the candidate dataset characteristics used as an input feature for the
dataset-quality scorer. Moved verbatim out of ``notebooks/EDA.py`` so that
characterization scripts and the notebook share a single implementation.

Operates on a plain ``(T, D)`` array of per-frame vectors (usually ``action``,
but ``observation.state`` works too), so it is independent of how the episode
was loaded.
"""

import numpy as np


def temporal_smoothness(vecs: np.ndarray) -> float:
    """Lower = smoother. Mean L2 distance between consecutive action/state vectors."""
    diffs = np.diff(vecs, axis=0)
    return float(np.mean(np.linalg.norm(diffs, axis=1)))
