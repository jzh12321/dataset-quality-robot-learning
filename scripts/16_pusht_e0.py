"""E0 feasibility gate on Push-T: does demonstration quality move the outcome?

Push-T is the second task in this study. HYDRA coffee stays the real-data case,
but it has no task success, so every outcome there is a proxy. Push-T supplies
what HYDRA cannot: the policy is rolled out in the same environment the demos
came from, and the environment reports true coverage and success.

The gate asks only whether the outcome discriminates at all. If two subsets at
opposite extremes of one dataset property score the same, the outcome variable
is degenerate and the full sweep would be wasted compute.

Outcome is `coverage`, not `is_success`: across the 206 human demonstrations the
best final reward is 0.9489, so the 0.95 success threshold is almost never met
even by people, and a binary outcome would read zero everywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = "lerobot/pusht"
VIDEO = "videos/observation.image/chunk-000/file-000.mp4"
DATA = "data/chunk-000/file-000.parquet"


def load_table() -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(REPO, repo_type="dataset", filename=DATA))


def decode_frames(cache_dir: Path, needed: set[int], table: pd.DataFrame,
                  image_size: int) -> dict[int, np.ndarray]:
    """Decode the episodes we need, caching each to its own .npy.

    All 206 episodes share one mp4 whose frames run in the table's global row
    order, so one sequential pass is cheaper than seeking per episode.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames: dict[int, np.ndarray] = {}
    missing = []
    for episode in sorted(needed):
        path = cache_dir / f"ep{episode:04d}.npy"
        if path.exists():
            frames[episode] = np.load(path)
        else:
            missing.append(episode)
    if not missing:
        return frames

    print(f"  decoding {len(missing)} episodes from video ...", flush=True)
    rows = table.sort_values("index")
    episode_of = rows["episode_index"].to_numpy()
    wanted = set(missing)
    buckets: dict[int, list[np.ndarray]] = {e: [] for e in wanted}
    capture = cv2.VideoCapture(hf_hub_download(REPO, repo_type="dataset", filename=VIDEO))
    if not capture.isOpened():
        raise RuntimeError("could not open the Push-T video")
    try:
        for global_index in range(len(rows)):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"video ended early at frame {global_index}")
            episode = int(episode_of[global_index])
            if episode in wanted:
                frame = cv2.resize(frame, (image_size, image_size),
                                   interpolation=cv2.INTER_AREA)
                buckets[episode].append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    for episode, stack in buckets.items():
        array = np.asarray(stack, dtype=np.uint8)
        np.save(cache_dir / f"ep{episode:04d}.npy", array)
        frames[episode] = array
    return frames


class PushTBC(nn.Module):
    """Small vision policy: 96x96 RGB plus agent position -> absolute target."""

    def __init__(self, image_size: int = 96, width: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width * 4, width * 4, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(width * 4 + 2, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 2),
        )

    def forward(self, image, state):
        return self.head(torch.cat([self.encoder(image), state], dim=1))


def build_arrays(episodes, frames, table):
    images, states, actions = [], [], []
    for episode in episodes:
        rows = table[table.episode_index == episode].sort_values("frame_index")
        state = np.stack(rows["observation.state"].to_numpy()).astype(np.float32)
        action = np.stack(rows["action"].to_numpy()).astype(np.float32)
        frame = frames[episode]
        n = min(len(frame), len(state), len(action))
        images.append(frame[:n]); states.append(state[:n]); actions.append(action[:n])
    return (np.concatenate(images), np.concatenate(states), np.concatenate(actions))


def train(images, states, actions, *, epochs, batch_size, seed, device, image_size):
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = PushTBC(image_size).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    # Push-T coordinates span 0..512; centre and scale so the regression target
    # and the position input are both O(1).
    scale = 512.0
    x_image = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255.0)
    x_state = torch.from_numpy(states / scale * 2 - 1)
    y = torch.from_numpy(actions / scale * 2 - 1)
    n = len(y)
    history = []
    for epoch in range(epochs):
        order = torch.randperm(n)
        total = 0.0
        policy.train()
        for start in range(0, n, batch_size):
            index = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = F.mse_loss(policy(x_image[index].to(device), x_state[index].to(device)),
                              y[index].to(device))
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
        history.append(total / n)
        print(f"    epoch {epoch + 1:2d}/{epochs}  train_mse {history[-1]:.5f}", flush=True)
    return policy, history


@torch.no_grad()
def evaluate(policy, *, episodes, max_steps, device, image_size, seed0=1000):
    import gymnasium as gym
    import gym_pusht
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    policy.eval()
    finals, maxima, successes = [], [], []
    for k in range(episodes):
        obs, info = env.reset(seed=seed0 + k)
        best = 0.0
        ok = False
        for _ in range(max_steps):
            pixels = cv2.resize(np.asarray(obs["pixels"]), (image_size, image_size),
                                interpolation=cv2.INTER_AREA)
            image = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)[None].to(device)
            state = torch.tensor((np.asarray(obs["agent_pos"], dtype=np.float32) / 512.0 * 2 - 1),
                                 dtype=torch.float32)[None].to(device)
            action = policy(image, state)[0].cpu().numpy()
            action = np.clip((action + 1) / 2 * 512.0, 0, 512).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            best = max(best, float(info["coverage"]))
            ok |= bool(info["is_success"])
            if terminated or truncated:
                break
        finals.append(float(info["coverage"]))
        maxima.append(best)
        successes.append(ok)
    env.close()
    return np.array(finals), np.array(maxima), np.array(successes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--eval-episodes", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("results/pusht_e0.csv"))
    args = parser.parse_args()

    table = load_table()
    cache = Path("data/processed/pusht_frame_cache") / f"{args.image_size}"
    records = []
    for subset_path in args.subsets:
        definition = json.loads(Path(subset_path).read_text())
        episodes = definition["episode_ids"]
        print(f"\n=== {definition['name']} ({len(episodes)} episodes) ===", flush=True)
        frames = decode_frames(cache, set(episodes), table, args.image_size)
        images, states, actions = build_arrays(episodes, frames, table)
        print(f"  {len(actions)} transitions", flush=True)
        for seed in args.seeds:
            print(f"  seed {seed}", flush=True)
            policy, history = train(images, states, actions, epochs=args.epochs,
                                    batch_size=args.batch_size, seed=seed,
                                    device=args.device, image_size=args.image_size)
            finals, maxima, successes = evaluate(
                policy, episodes=args.eval_episodes, max_steps=args.max_steps,
                device=args.device, image_size=args.image_size)
            records.append({
                "subset": definition["name"], "seed": seed,
                "train_mse": history[-1],
                "coverage_final_mean": finals.mean(), "coverage_final_std": finals.std(),
                "coverage_max_mean": maxima.mean(), "coverage_max_std": maxima.std(),
                "success_rate": successes.mean(), "eval_episodes": args.eval_episodes,
                "transitions": len(actions),
                **{f"feat_{k}": v for k, v in definition.get("feature_summary", {}).items()},
            })
            print(f"    -> coverage final {finals.mean():.3f}+-{finals.std():.3f} | "
                  f"max {maxima.mean():.3f} | success {successes.mean():.2f}", flush=True)

    frame = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")
    print(frame[["subset", "seed", "train_mse", "coverage_final_mean",
                 "coverage_max_mean", "success_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
