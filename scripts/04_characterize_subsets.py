"""Stage 04 -- characterize every generated subset."""

from pathlib import Path
import json

import pandas as pd

from src.data.subset import HydraSubset


DATASET_PATH = Path("data/raw/stanford_hydra_dataset")
EPISODES_PATH = Path("data/processed/episodes.csv")
SUBSETS_DIR = Path("data/subsets")

OUTPUT_DIR = Path(
    "results/characterization/subset_metrics"
)


def characterize_subset(
    subset_path,
):
    """Load one subset definition and calculate its metrics."""

    # Read the subset definition.
    with open(
        subset_path,
        "r",
    ) as f:
        definition = json.load(f)

    # Reconstruct the subset from its episode IDs.
    subset = HydraSubset(
        dataset_path=DATASET_PATH,
        episodes_csv=EPISODES_PATH,
        task=definition["task"],
        episode_ids=definition["episode_ids"],
        name=definition["name"],
    )

    # Calculate the same metrics used in Stage 02.
    metrics = subset.compute_metrics()

    return {
        "subset": subset.summary(),
        "metrics": metrics,
    }


def main() -> None:
    """Characterize every generated subset."""

    # Create the output directory.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Find every subset definition.
    subset_files = sorted(
        SUBSETS_DIR.glob(
            "*/*.json"
        )
    )

    print(
        f"Found {len(subset_files)} subset definitions."
    )

    # ---------------------------------------------------------
    # Characterize every subset.
    # ---------------------------------------------------------

    for subset_path in subset_files:

        print()
        print(
            f"Characterizing: {subset_path}"
        )

        result = characterize_subset(
            subset_path
        )

        # Use the subset filename as the output filename.
        output_path = (
            OUTPUT_DIR
            / subset_path.parent.name
            / subset_path.name
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            output_path,
            "w",
        ) as f:
            json.dump(
                result,
                f,
                indent=2,
            )

        print(
            f"Saved: {output_path}"
        )

    print()
    print("Stage 04 complete.")
    print(
        f"Subset metrics: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()