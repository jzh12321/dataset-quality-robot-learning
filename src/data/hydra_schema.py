"""What HYDRA's arrays actually mean, and the conversions that follow from it.

LeRobot names the dimensions `motor_0..motor_7`, which says nothing. The layout
below was recovered from `meta/stats.json` plus the real parquet, not guessed:

``observation.state`` (8,)
    [0:3]  EEF position, metres, robot base frame
           x in [0.16, 0.78], y in [-0.34, 0.36], z in [0.09, 0.64];
           0.44-0.79 m from base, inside the Panda's ~0.855 m reach.
    [3:6]  EEF orientation as Euler angles, radians, **XYZ extrinsic**
           (equivalently ZYX intrinsic). Verified by picking the convention
           that makes the SO(3) path smooth: median geodesic step 0.0138 rad
           with zero jumps over 0.5 rad.
    [6]    DEAD -- exactly 0.0 across all 358234 frames. Dropped from the
           policy input; feeding a constant costs a weight and buys nothing.
    [7]    Gripper width, metres, 0 to ~0.08 (a Panda's full span).

``action`` (7,)
    [0:3]  COMMANDED position delta, metres, clipped at +/-0.025
    [3:6]  COMMANDED orientation delta, radians, clipped at +/-0.25
    [6]    Gripper, binary {0, 1}. 1 = open (mean width 0.074) and
           0 = close (mean width 0.025).

``next.reward`` / ``next.done``
    Identical, and 1 only on the final frame of all 570 episodes. An
    end-of-episode marker, NOT a success signal -- every demo is an expert
    demo, so there is nothing to discriminate.

Two consequences that drive the rest of the code
------------------------------------------------
1. **The action deltas are commands, not outcomes.** Best-fit
   `achieved = k * commanded` gives k = 0.39 / 0.61 / 0.51 per axis, and
   integrating actions over one episode drifts 0.39 m. Anything that needs real
   motion must use the state difference, never the action.
2. **Euler angles must never be differenced or regressed raw.** Roll is bimodal
   at -pi (194008 frames) and +pi (86880 frames) -- the same physical rotation --
   with ~54 frames in between. Their mean is 0, which is the opposite rotation.
   Orientation therefore travels as a rotation matrix and is learned in the
   continuous 6-D form of Zhou et al. 2019.
"""

from __future__ import annotations

import numpy as np

STATE_DIM = 8
ACTION_DIM = 7

POSITION_SLICE = slice(0, 3)
EULER_SLICE = slice(3, 6)
DEAD_STATE_DIMS = (6,)
GRIPPER_STATE_DIM = 7
GRIPPER_ACTION_DIM = 6

EULER_CONVENTION = "xyz_extrinsic"
GRIPPER_MAX_WIDTH = 0.08

# Observation the policy sees: the 8-D state minus the dead dimension.
OBS_DIM = STATE_DIM - len(DEAD_STATE_DIMS)
# Prediction target: [position delta (3), relative rotation 6-D (6), gripper (1)].
TARGET_DIM = 10


# -- Euler <-> rotation matrix (XYZ extrinsic) ----------------------------
def euler_to_matrix(euler) -> np.ndarray:
    """XYZ *extrinsic* Euler angles -> rotation matrix: R = Rz @ Ry @ Rx."""
    a, b, c = np.asarray(euler, dtype=float)
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return np.array([
        [cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
        [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
        [-sb,     cb * sa,                cb * ca],
    ])


def matrix_to_euler(matrix: np.ndarray) -> np.ndarray:
    """Inverse of `euler_to_matrix`. Returns [roll, pitch, yaw]."""
    matrix = np.asarray(matrix, dtype=float)
    pitch = np.arcsin(np.clip(-matrix[2, 0], -1.0, 1.0))
    roll = np.arctan2(matrix[2, 1], matrix[2, 2])
    yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
    return np.array([roll, pitch, yaw])


# -- continuous 6-D rotation representation (Zhou et al. 2019) ------------
def matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """First two columns of R, flattened. Continuous, so it is safe to regress."""
    matrix = np.asarray(matrix, dtype=float)
    return np.concatenate([matrix[:, 0], matrix[:, 1]])


def rot6d_to_matrix(rot6d) -> np.ndarray:
    """Gram-Schmidt the 6-D form back to a proper rotation matrix."""
    rot6d = np.asarray(rot6d, dtype=float).reshape(6)
    a1, a2 = rot6d[:3], rot6d[3:]
    norm = np.linalg.norm(a1)
    b1 = a1 / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    a2 = a2 - np.dot(b1, a2) * b1
    norm2 = np.linalg.norm(a2)
    # Degenerate input (parallel columns): pick any vector orthogonal to b1.
    if norm2 <= 1e-9:
        fallback = np.array([0.0, 0.0, 1.0]) if abs(b1[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        a2 = fallback - np.dot(b1, fallback) * b1
        norm2 = np.linalg.norm(a2)
    b2 = a2 / norm2
    return np.stack([b1, b2, np.cross(b1, b2)], axis=1)


# -- state / target plumbing ----------------------------------------------
def state_position(state) -> np.ndarray:
    return np.asarray(state, dtype=float)[..., POSITION_SLICE]


def state_rotation(state) -> np.ndarray:
    return euler_to_matrix(np.asarray(state, dtype=float)[EULER_SLICE])


def state_gripper_width(state) -> float:
    return float(np.asarray(state, dtype=float)[GRIPPER_STATE_DIM])


def policy_observation(state) -> np.ndarray:
    """Drop the dead dimension: (..., 8) -> (..., 7)."""
    state = np.asarray(state, dtype=np.float32)
    keep = [i for i in range(STATE_DIM) if i not in DEAD_STATE_DIMS]
    return state[..., keep]


def make_target(state_t, state_next, action_t) -> np.ndarray:
    """The 10-D regression target for one transition.

    Position delta comes from the STATE difference, which is what the arm
    actually did -- the action is only what was asked for, and is tracked at
    39-61% depending on the axis. Rotation travels as a relative rotation in
    6-D so that the +/-pi roll seam cannot corrupt it.
    """
    delta_position = np.asarray(state_next, dtype=float)[POSITION_SLICE] - np.asarray(
        state_t, dtype=float
    )[POSITION_SLICE]
    relative = state_rotation(state_next) @ state_rotation(state_t).T
    gripper = np.asarray(action_t, dtype=float)[GRIPPER_ACTION_DIM]
    return np.concatenate(
        [delta_position, matrix_to_rot6d(relative), [gripper]]
    ).astype(np.float32)


def decode_target(target):
    """10-D prediction -> (position delta, relative rotation matrix, gripper)."""
    target = np.asarray(target, dtype=float).reshape(TARGET_DIM)
    return target[:3], rot6d_to_matrix(target[3:9]), float(target[9])


def episode_pairs(episode: dict):
    """(observations, targets) for one episode, aligned so target[t] follows obs[t]."""
    state, action = episode["state"], episode["action"]
    n = min(len(state), len(action)) - 1
    if n < 1:
        empty_obs = np.empty((0, OBS_DIM), dtype=np.float32)
        return empty_obs, np.empty((0, TARGET_DIM), dtype=np.float32)
    observations = policy_observation(state[:n])
    targets = np.stack([make_target(state[t], state[t + 1], action[t]) for t in range(n)])
    return observations.astype(np.float32), targets.astype(np.float32)
