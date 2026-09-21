"""Trajectory redundancy across a collection of episodes.

One of the candidate dataset characteristics used as an input feature for the
dataset-quality scorer. Unlike smoothness and diversity this is a *set-level*
metric: it needs several episodes, so it is only meaningful for a task or a
subset, never for a single episode.

Moved verbatim out of ``notebooks/EDA.py`` so that characterization scripts and
the notebook share a single implementation.
"""

import numpy as np


def trajectory_redundancy(episode_vecs: list[np.ndarray]) -> float:
    """
    Higher = more redundant. Average cosine similarity between the
    (resampled-to-equal-length) trajectories of a set of episodes.
    """
    if len(episode_vecs) < 2:
        return float("nan")
    target_len = min(len(v) for v in episode_vecs)
    resampled = [v[np.linspace(0, len(v) - 1, target_len).astype(int)].flatten()
                 for v in episode_vecs]
    sims = []
    for i in range(len(resampled)):
        for j in range(i + 1, len(resampled)):
            a, b = resampled[i], resampled[j]
            sims.append(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
    return float(np.mean(sims))
