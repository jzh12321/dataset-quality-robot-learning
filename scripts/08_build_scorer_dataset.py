"""Stage 08 -- join subset characteristics with downstream policy performance.

Reads   : results/characterization/subset_metrics/  (features X)
          results/evaluations/                      (performance y)
Writes  : results/scorer/scorer_dataset.csv

One row per subset:

    subset D_i -> dataset features X_i -> observed policy performance y_i

This is the supervised dataset for our own scorer, and the only place the
pre-training and post-training halves of the pipeline meet. The join key is the
subset ID; the seed and policy run ID travel with each row so repeated training
runs on one subset stay distinguishable.
"""


def main() -> None:
    raise NotImplementedError("Stage 08 not implemented yet.")


if __name__ == "__main__":
    main()
