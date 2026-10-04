"""Running trained policies and saving raw rollout trajectories.

Loads a checkpoint, executes it, and writes raw trajectories plus rollout
metadata (MJCF, seed, checkpoint, subset ID) to ``results/rollouts/``.

Deliberately computes no success rates or scores: rollouts are the expensive
step, and keeping generation separate from evaluation means stage 07 metrics can
be redefined without re-running a single policy.

* ``mujoco_franka`` -- MuJoCo Franka Panda driven by 7-D EEF actions.

HYDRA is real-robot data, so no simulator reproduces its kitchen tasks and there
is no task reward to collect. What this measures instead is whether the
commanded EEF trajectory is executable and demo-like. See the module docstring
for what that does and does not capture.

Used by ``scripts/06_rollout_policy.py``.
"""

from .mujoco_franka import FrankaEEFEnv

__all__ = ["FrankaEEFEnv"]
