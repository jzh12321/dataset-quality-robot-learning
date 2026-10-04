from src.data.hydra_loader import HydraLoader

loader = HydraLoader("data/raw/stanford_hydra_dataset")

print("Number of data files:", len(loader.data_files))
print("FPS:", loader.info["fps"])
print("Total episodes:", loader.info["total_episodes"])

episode = loader.load_episode(0)

print("Episode ID:", episode["episode_id"])
print("Task:", episode["task"])
print("State shape:", episode["state"].shape)
print("Action shape:", episode["action"].shape)
print("Number of frames:", len(episode["frame_index"]))