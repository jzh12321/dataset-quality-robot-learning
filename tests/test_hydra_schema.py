"""Tests for the decoded HYDRA schema.

These pin the two facts that were recovered from the data rather than assumed:
the Euler convention, and that orientation must survive the +/-pi roll seam.
"""

import numpy as np
import pytest

from src.data import hydra_schema as schema


def test_euler_matrix_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        # Keep pitch away from +/-pi/2 where the XYZ decomposition is degenerate.
        euler = np.array([
            rng.uniform(-np.pi, np.pi),
            rng.uniform(-1.4, 1.4),
            rng.uniform(-np.pi, np.pi),
        ])
        recovered = schema.matrix_to_euler(schema.euler_to_matrix(euler))
        np.testing.assert_allclose(recovered, euler, atol=1e-9)


def test_euler_to_matrix_is_a_proper_rotation():
    rng = np.random.default_rng(1)
    for _ in range(50):
        matrix = schema.euler_to_matrix(rng.uniform(-np.pi, np.pi, 3))
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1.0)


def test_euler_convention_is_xyz_extrinsic():
    """R = Rz @ Ry @ Rx. A pure roll must rotate about world x."""
    matrix = schema.euler_to_matrix([np.pi / 2, 0, 0])
    np.testing.assert_allclose(matrix @ np.array([0, 1, 0]), [0, 0, 1], atol=1e-12)
    assert schema.EULER_CONVENTION == "xyz_extrinsic"


def test_rot6d_round_trip():
    rng = np.random.default_rng(2)
    for _ in range(200):
        matrix = schema.euler_to_matrix(rng.uniform(-np.pi, np.pi, 3))
        recovered = schema.rot6d_to_matrix(schema.matrix_to_rot6d(matrix))
        np.testing.assert_allclose(recovered, matrix, atol=1e-9)


def test_rot6d_survives_the_roll_seam():
    """The whole reason for the 6-D form: +pi and -pi are the SAME rotation,
    but their numeric mean is 0, which is the opposite rotation."""
    near_plus = schema.euler_to_matrix([np.pi - 1e-4, 0.1, 0.2])
    near_minus = schema.euler_to_matrix([-np.pi + 1e-4, 0.1, 0.2])
    np.testing.assert_allclose(near_plus, near_minus, atol=1e-3)

    six_a = schema.matrix_to_rot6d(near_plus)
    six_b = schema.matrix_to_rot6d(near_minus)
    np.testing.assert_allclose(six_a, six_b, atol=1e-3)

    # Averaging the 6-D forms stays valid; averaging raw angles does not.
    averaged = schema.rot6d_to_matrix((six_a + six_b) / 2)
    np.testing.assert_allclose(averaged, near_plus, atol=1e-3)

    naive = schema.euler_to_matrix([(np.pi - 1e-4 + -np.pi + 1e-4) / 2, 0.1, 0.2])
    assert not np.allclose(naive, near_plus, atol=0.5), "raw-angle mean should be wrong"


def test_rot6d_handles_degenerate_input():
    """An untrained net can emit parallel or zero columns; must not produce NaN."""
    for bad in (np.zeros(6), np.array([1.0, 0, 0, 2.0, 0, 0]), np.array([1e-12] * 6)):
        matrix = schema.rot6d_to_matrix(bad)
        assert np.all(np.isfinite(matrix))
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)


def test_policy_observation_drops_only_the_dead_dimension():
    state = np.arange(8, dtype=np.float32)
    observation = schema.policy_observation(state)
    assert observation.shape == (schema.OBS_DIM,)
    assert 6.0 not in observation.tolist()
    np.testing.assert_array_equal(observation, [0, 1, 2, 3, 4, 5, 7])


def test_make_and_decode_target_round_trip():
    state_t = np.array([0.4, 0.0, 0.5, 3.0, 0.1, -0.2, 0.0, 0.04], dtype=np.float32)
    state_next = np.array([0.41, 0.01, 0.49, 3.05, 0.12, -0.18, 0.0, 0.02], dtype=np.float32)
    action = np.zeros(7, dtype=np.float32)
    action[schema.GRIPPER_ACTION_DIM] = 1.0

    target = schema.make_target(state_t, state_next, action)
    assert target.shape == (schema.TARGET_DIM,)

    delta, relative, gripper = schema.decode_target(target)
    np.testing.assert_allclose(delta, state_next[:3] - state_t[:3], atol=1e-6)
    assert gripper == pytest.approx(1.0)
    # Applying the relative rotation to the start orientation gives the end one.
    np.testing.assert_allclose(
        relative @ schema.state_rotation(state_t),
        schema.state_rotation(state_next),
        atol=1e-6,
    )


def test_target_position_comes_from_state_not_action():
    """Regression: the action is a command tracked at only 39-61%."""
    state_t = np.array([0.4, 0, 0.5, 0, 0, 0, 0, 0.04], dtype=np.float32)
    state_next = np.array([0.405, 0, 0.5, 0, 0, 0, 0, 0.04], dtype=np.float32)
    action = np.array([0.02, 0, 0, 0, 0, 0, 1], dtype=np.float32)  # commanded 0.02
    delta, _, _ = schema.decode_target(schema.make_target(state_t, state_next, action))
    assert delta[0] == pytest.approx(0.005, abs=1e-6)  # achieved, not commanded


def test_episode_pairs_shapes_and_alignment():
    rng = np.random.default_rng(0)
    episode = {
        "state": rng.normal(size=(20, 8)).astype(np.float32),
        "action": rng.normal(size=(20, 7)).astype(np.float32),
    }
    observations, targets = schema.episode_pairs(episode)
    assert observations.shape == (19, schema.OBS_DIM)
    assert targets.shape == (19, schema.TARGET_DIM)
    np.testing.assert_allclose(
        targets[0, :3], episode["state"][1][:3] - episode["state"][0][:3], atol=1e-6
    )


def test_episode_pairs_handles_too_short_episodes():
    episode = {"state": np.zeros((1, 8), np.float32), "action": np.zeros((1, 7), np.float32)}
    observations, targets = schema.episode_pairs(episode)
    assert len(observations) == 0 and len(targets) == 0
