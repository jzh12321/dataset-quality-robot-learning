"""Stage 03 -- build the experimental training subsets.

Reads   : data/processed/episodes.csv
          results/characterization/episode_metrics/   (for metric-based selection)
Writes  : data/subsets/<task>/<subset_id>.json

Each subset is a JSON definition and nothing more: episode IDs, selection
method, task, seed, size, and whatever thresholds the method used. No episode
data is ever copied -- a subset that duplicated frames could not be compared
against another subset on equal terms, and would silently double the raw data.

Planned selection methods: random at several sizes, high/low temporal
smoothness, high/low action diversity, and several redundancy levels.

Uses: src.data.subset
"""


def main() -> None:
    raise NotImplementedError(
        "Stage 03 not implemented yet. src.data.subset.HydraSubset already "
        "supports random_sample/select_episodes and save_definition."
    )


if __name__ == "__main__":
    main()
