"""Stage 05 -- train a robot policy on one subset.

Reads   : data/subsets/<task>/<subset_id>.json, configs/policy/<name>.yaml
Writes  : results/policies/<run_id>/  (checkpoint, resolved config, subset ID,
                                       seed, training logs)

Takes the subset definition as an opaque list of episode IDs: the policy and its
training config are independent of how those episodes were selected, so the same
architecture can be trained across every subset without modification.

Everything needed to reproduce the run is written next to the checkpoint.

Uses: src.policies, src.data.subset
"""


def main() -> None:
    raise NotImplementedError("Stage 05 not implemented yet.")


if __name__ == "__main__":
    main()
