"""Stage 09 -- train the dataset-quality scorer.

Reads   : results/scorer/scorer_dataset.csv, configs/scorer/<name>.yaml
Writes  : results/scorer/<run_id>/  (model, resolved config, seed, train log)

Fits f(X) -> y: predict downstream policy performance from dataset
characteristics alone, without training a policy.

Uses: src.scorer
"""


def main() -> None:
    raise NotImplementedError("Stage 09 not implemented yet.")


if __name__ == "__main__":
    main()
