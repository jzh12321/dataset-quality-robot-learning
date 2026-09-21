"""Stage 06 -- roll out a trained policy in the evaluation environment.

Reads   : results/policies/<run_id>/  (checkpoint + config)
Writes  : results/rollouts/<run_id>/  (raw trajectories + rollout metadata)

Saves raw trajectories only. No success rates, no scores -- rollouts are the
expensive step, and keeping them separate from evaluation means stage 07 metrics
can be redefined without re-running a single policy.

Rollout metadata records env version, seed, checkpoint and subset ID.

Uses: src.rollout
"""


def main() -> None:
    raise NotImplementedError("Stage 06 not implemented yet.")


if __name__ == "__main__":
    main()
