"""Action diversity of a trajectory or of a collection of trajectories.

One of the candidate dataset characteristics used as an input feature for the
dataset-quality scorer. Moved verbatim out of ``notebooks/EDA.py`` so that
characterization scripts and the notebook share a single implementation.

Operates on a plain ``(T, D)`` array of per-frame vectors. To measure diversity
over a set of episodes, concatenate their action arrays before calling this.
"""

import numpy as np


def action_diversity(vecs: np.ndarray) -> float:
    """Higher = more diverse. Mean per-dimension variance."""
    return float(np.mean(np.var(vecs, axis=0)))
