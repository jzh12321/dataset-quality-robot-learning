"""Reusable dataset-characterization metrics.

Every metric here takes plain numpy arrays and returns plain Python numbers, so
the same function can be applied to a single episode, a whole task, or a
generated subset without knowing anything about how episodes were loaded.

Add a new metric as its own module and re-export it below.
"""

from .action_diversity import action_diversity
from .smoothness import temporal_smoothness
from .trajectory_redundancy import trajectory_redundancy

__all__ = [
    "temporal_smoothness",
    "action_diversity",
    "trajectory_redundancy",
]
