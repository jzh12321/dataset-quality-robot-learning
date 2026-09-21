"""Stage 01 -- validate the raw dataset and write the processed episode index.

Reads   : data/raw/stanford_hydra_dataset/  (read-only, never modified)
Writes  : data/processed/episodes.csv
          data/processed/tasks.csv
          data/processed/excluded_episodes.csv

The episode is the atomic unit for the whole project, so this script fixes the
episode vocabulary everything else refers to. episodes.csv holds raw metadata
only -- episode_id, task, frame count, fps, source file -- and no derived
metrics; those belong in results/characterization/ (stage 02).

Excluded episodes are recorded with a reason rather than deleted, so the
exclusion set is reviewable and reproducible.

Uses: src.data.hydra_loader, src.data.validation
"""


def main() -> None:
    raise NotImplementedError(
        "Stage 01 not implemented yet. The loading logic currently lives in the "
        "Step 0 cells of notebooks/EDA.py."
    )


if __name__ == "__main__":
    main()
