"""Tests for the MuJoCo Franka EEF harness.

These pin down the two bugs that made the first version unusable: a commanded
delta drifting the wrong way, and gravity droop polluting the tracking metric.

Skipped when mujoco or a Franka MJCF is unavailable.
"""

import numpy as np
import pytest

pytest.importorskip("mujoco")

try:
    from src.rollout.mujoco_franka import FrankaEEFEnv, default_model_path

    default_model_path()
except Exception as exc:  # pragma: no cover
    pytest.skip(f"no Franka MJCF available: {exc}", allow_module_level=True)


@pytest.fixture
def env():
    e = FrankaEEFEnv(action_mode="delta")
    e.reset()
    return e


def test_model_discovery_finds_arm_and_gripper(env):
    assert len(env.arm_joint_ids) == 7
    assert len(env.arm_actuator_ids) == 7
    assert env.gripper_actuator_id is not None


def test_bad_body_name_lists_what_is_available():
    with pytest.raises(ValueError, match="Available:"):
        FrankaEEFEnv(eef_body="not_a_body")


def test_bad_action_mode_is_rejected():
    with pytest.raises(ValueError, match="action_mode must be"):
        FrankaEEFEnv(action_mode="velocity")


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_commanded_delta_moves_the_tcp_the_right_way(axis):
    """Regression: gravity droop once turned a +0.1 m z command into -0.023 m."""
    env = FrankaEEFEnv(action_mode="delta")
    env.reset()
    start, _ = env.tcp_pose()
    action = np.zeros(7)
    action[axis] = 0.004
    for _ in range(20):
        info = env.step(action)
    achieved = (info["tcp_position"] - start)[axis]
    assert achieved > 0, "TCP moved opposite to the command"
    assert abs(achieved - 0.08) < 0.005, f"tracking off by {abs(achieved - 0.08) * 1000:.1f} mm"


def test_gravity_compensation_removes_hold_still_drift():
    on = FrankaEEFEnv(gravity_compensation=True)
    on.reset()
    start, _ = on.tcp_pose()
    for _ in range(30):
        info = on.step(np.zeros(7))
    drift_on = np.linalg.norm(info["tcp_position"] - start)

    off = FrankaEEFEnv(gravity_compensation=False)
    off.reset()
    start_off, _ = off.tcp_pose()
    for _ in range(30):
        info = off.step(np.zeros(7))
    drift_off = np.linalg.norm(info["tcp_position"] - start_off)

    assert drift_on < 1e-5, f"compensated drift {drift_on * 1000:.3f} mm"
    assert drift_off > drift_on, "compensation should make a measurable difference"


def test_harness_is_deterministic():
    """Required for eef deviation to mean anything across runs."""
    actions = np.random.default_rng(0).normal(scale=0.01, size=(30, 7))
    paths = []
    for _ in range(2):
        env = FrankaEEFEnv(action_mode="delta")
        env.reset()
        paths.append(np.array([env.step(a)["tcp_position"] for a in actions]))
    np.testing.assert_array_equal(paths[0], paths[1])


def test_ik_residual_flags_unreachable_commands():
    """ik_residual is how an evaluator tells a bad policy from a good one."""
    reachable = FrankaEEFEnv(action_mode="delta")
    reachable.reset()
    small = [reachable.step(np.array([0.002, 0, 0, 0, 0, 0, 0]))["ik_residual"]
             for _ in range(20)]

    runaway = FrankaEEFEnv(action_mode="delta")
    runaway.reset()
    big = [runaway.step(np.array([0.05, 0, 0, 0, 0, 0, 0]))["ik_residual"]
           for _ in range(60)]

    assert np.mean(small) < 1e-3
    assert np.mean(big) > 0.1


def test_stays_finite_under_random_actions():
    """An untrained policy emits garbage; the sim must not blow up."""
    env = FrankaEEFEnv(action_mode="delta")
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(200):
        info = env.step(rng.normal(scale=0.05, size=7))
        assert not info["unstable"]
    assert np.all(np.isfinite(env.data.qpos))


def test_absolute_mode_reaches_a_target():
    env = FrankaEEFEnv(action_mode="absolute")
    env.reset()
    start, rotvec = env.tcp_pose()
    target = start + np.array([0.05, 0.05, -0.05])
    for _ in range(40):
        info = env.step(np.concatenate([target, rotvec, [0.0]]))
    assert np.linalg.norm(info["tcp_position"] - target) < 1e-3


def test_joint_limits_are_respected():
    env = FrankaEEFEnv(action_mode="delta")
    env.reset()
    for _ in range(80):
        env.step(np.array([0, 0, -0.05, 0, 0, 0, 0]))  # drive into the floor
    qpos = env.arm_qpos
    assert np.all(qpos >= env.arm_ranges[:, 0] - 1e-3)
    assert np.all(qpos <= env.arm_ranges[:, 1] + 1e-3)
