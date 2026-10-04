from pathlib import Path

from src.data.subset import HydraSubset


DATASET_PATH = Path("data/raw/stanford_hydra_dataset")
EPISODES_PATH = Path("data/processed/episodes.csv")


subset = HydraSubset(
    dataset_path=DATASET_PATH,
    episodes_csv=EPISODES_PATH,
    task="make a cup of coffee with the keurig machine",
)

print(subset)

print()
print("Number of episodes:", len(subset))

print()
print("First episode ID:", subset.episode_ids[0])

print()
print("Loading first episode...")

episode = subset.get_episode(
    subset.episode_ids[0]
)

print("State shape:", episode["state"].shape)
print("Action shape:", episode["action"].shape)
print("Number of frames:", len(episode["frame_index"]))

print()
print("Computing metrics...")

metrics = subset.compute_metrics()

print()
print("Temporal smoothness:")
print(metrics["temporal_smoothness"]["mean"])

print()
print("Action diversity:")
print(metrics["action_diversity"]["value"])

print()
print("Trajectory redundancy:")
print(metrics["trajectory_redundancy"]["value"])