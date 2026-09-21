"""Stage 10 -- evaluate the scorer on held-out data.

Reads   : results/scorer/<run_id>/, results/scorer/scorer_dataset.csv
Writes  : results/scorer/<run_id>/evaluation.json

Splits must be held out by subset, task, or dataset -- not by row. Subsets drawn
from the same task share episodes, so a random row split would leak.

Uses: src.scorer
"""


def main() -> None:
    raise NotImplementedError("Stage 10 not implemented yet.")


if __name__ == "__main__":
    main()
