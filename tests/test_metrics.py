"""Smoke tests for the characterization metrics.

Deliberately minimal: these check the sign/direction of each metric and that
they are importable from src.metrics, so the notebook and scripts/02 cannot
silently lose them. Run with `pytest` from the repository root.
"""

import numpy as np

from src.metrics import action_diversity, temporal_smoothness, trajectory_redundancy


def test_smoothness_is_lower_for_a_smoother_trajectory():
    smooth = np.linspace(0.0, 1.0, 50).reshape(-1, 1)
    jagged = np.tile([[0.0], [1.0]], (25, 1))
    assert temporal_smoothness(smooth) < temporal_smoothness(jagged)


def test_diversity_is_higher_for_a_more_varied_trajectory():
    constant = np.ones((50, 3))
    varied = np.random.default_rng(0).normal(size=(50, 3))
    assert action_diversity(constant) < action_diversity(varied)


def test_redundancy_is_higher_for_identical_episodes():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(30, 4))
    identical = [base.copy(), base.copy(), base.copy()]
    assorted = [rng.normal(size=(30, 4)) for _ in range(3)]
    assert trajectory_redundancy(identical) > trajectory_redundancy(assorted)


def test_redundancy_needs_at_least_two_episodes():
    assert np.isnan(trajectory_redundancy([np.zeros((10, 2))]))
