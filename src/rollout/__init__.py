"""Running trained policies in the evaluation environment.

Intended responsibility
-----------------------
Load a checkpoint, run it for N episodes, and write the raw trajectories and
rollout metadata (env, seed, checkpoint, subset ID) to ``results/rollouts/``.

Deliberately computes no success rates or scores: rollouts are expensive, and
keeping generation separate from evaluation means evaluation metrics can change
without re-running any policy.

Used by ``scripts/06_rollout_policy.py``. Not implemented yet.
"""
