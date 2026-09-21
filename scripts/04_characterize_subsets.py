"""Stage 04 -- characterize every generated subset.

Reads   : data/subsets/<task>/<subset_id>.json
Writes  : results/characterization/subset_metrics/<subset_id>.json

Runs exactly the same metrics as stage 02, over subsets instead of full tasks.
These measurements become the feature vector X_i for subset D_i in the scorer
dataset, so they must be computed before any policy is trained on the subset --
nothing here may depend on downstream performance.

Uses: src.data.subset, src.metrics
"""


def main() -> None:
    raise NotImplementedError("Stage 04 not implemented yet.")


if __name__ == "__main__":
    main()
