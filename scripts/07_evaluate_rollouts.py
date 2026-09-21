"""Stage 07 -- turn saved rollouts into downstream performance numbers.

Reads   : results/rollouts/<run_id>/
Writes  : results/evaluations/<run_id>.json

Produces the y side of the scorer dataset: success rate, task completion,
reward, and whatever else we decide measures policy quality. Reads rollouts off
disk and never touches a policy, so it is cheap to re-run with new metrics.

Uses: src.rollout
"""


def main() -> None:
    raise NotImplementedError("Stage 07 not implemented yet.")


if __name__ == "__main__":
    main()
