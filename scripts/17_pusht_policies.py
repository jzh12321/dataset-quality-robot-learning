"""Push-T policies along the architecture axis: action chunking and observation history.

E0 run 1 failed its gate because the policy sat at 6% of human performance.
Training had converged by epoch 2 and all seeds landed within 1% of each other,
so the ceiling was not optimisation: a single-step MSE policy regresses to the
conditional mean, and Push-T's expert actions are multimodal (either side of the
block is correct), so the mean of two correct pushes is a wrong one.

This script adds the two architecture changes that address it directly:

    --chunk H     predict H future actions and execute them open loop (A1).
                  Committing to a chunk stops the policy re-averaging across
                  modes at every step, which is what erases the decision.
    --history N   stack the last N observation frames (A3). One frame cannot
                  show which way the block is already moving.

--chunk 1 --history 1 reproduces A0, the baseline that failed, so the
comparison is exact.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts_lib_pusht import (  # noqa: E402
    SCALE, decode_frames, load_table,
)

# Deltas are normalized by a constant, never by a per-dataset statistic: a
# dataset-dependent scale would put each subset on its own loss axis and make
# the numbers incomparable, which is exactly the bug this mode exists to fix.
DELTA_SCALE = 64.0


class SpatialSoftmax(nn.Module):
    """Collapse a feature map to the expected image position of each channel.

    Global average pooling answers "how much of this feature is present", which
    discards the only thing Push-T is about: where the block and the pusher are.
    This keeps the location and drops the magnitude instead.
    """

    def forward(self, feature):
        b, c, h, w = feature.shape
        weight = F.softmax(feature.reshape(b, c, h * w), dim=-1).reshape(b, c, h, w)
        xs = torch.linspace(-1, 1, w, device=feature.device, dtype=feature.dtype)
        ys = torch.linspace(-1, 1, h, device=feature.device, dtype=feature.dtype)
        x = (weight.sum(dim=2) * xs).sum(dim=-1)
        y = (weight.sum(dim=3) * ys).sum(dim=-1)
        return torch.cat([x, y], dim=1)


class ChunkedBC(nn.Module):
    """Vision policy over stacked frames, predicting a chunk of future actions."""

    def __init__(self, chunk: int, history: int, width: int = 32,
                 encoder: str = "avgpool"):
        super().__init__()
        self.chunk, self.history = chunk, history
        trunk = [
            nn.Conv2d(3 * history, width, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1), nn.ReLU(),
        ]
        if encoder == "spatial":
            # One more stride would take the map to 6x6; spatial softmax wants
            # resolution, so the last layer keeps it at 12x12 instead.
            trunk += [nn.Conv2d(width * 4, width * 4, 3, stride=1, padding=1), nn.ReLU(),
                      SpatialSoftmax()]
            visual = width * 8
        else:
            trunk += [nn.Conv2d(width * 4, width * 4, 3, stride=2, padding=1), nn.ReLU(),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten()]
            visual = width * 4
        self.encoder = nn.Sequential(*trunk)
        self.head = nn.Sequential(
            nn.Linear(visual + 2 * history, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 2 * chunk),
        )

    def forward(self, image, state):
        out = self.head(torch.cat([self.encoder(image), state], dim=1))
        return out.view(-1, self.chunk, 2)


def episode_tensors(frames, state, action, chunk, history):
    """Stacked-history observations and chunked action targets for one episode.

    Both ends are clamped by repeating: the first frames have no history and the
    last steps have no future, and dropping them would bias the dataset toward
    mid-episode behaviour.
    """
    n = min(len(frames), len(state), len(action))
    history_index = np.clip(np.arange(n)[:, None] - np.arange(history - 1, -1, -1)[None, :], 0, n - 1)
    chunk_index = np.clip(np.arange(n)[:, None] + np.arange(chunk)[None, :], 0, n - 1)
    images = frames[:n][history_index]            # (n, history, H, W, 3)
    images = images.transpose(0, 1, 4, 2, 3).reshape(n, history * 3, *frames.shape[1:3])
    states = state[:n][history_index].reshape(n, history * 2)
    targets = action[:n][chunk_index]             # (n, chunk, 2)
    return images, states, targets


def deltas(states, targets):
    """Each chunk step as a displacement from the position observed at that step.

    The last two columns of a stacked state are the current position, and every
    step of a chunk is referenced to that same one because the chunk is executed
    open loop from there.
    """
    return targets - states[:, None, -2:]


def identity_mse(states, targets):
    """Loss of the trivial policy that holds position, in absolute-action units.

    `agent_pos` is part of the observation, so a network can satisfy an absolute
    action target with a skip connection and learn nothing about the task. This
    is the number a real policy has to beat, and it scales with the dataset's
    step size, which is why raw MSE cannot be compared across subsets.
    """
    return float((((deltas(states, targets)) * 2.0 / SCALE) ** 2).mean())


def build(episodes, frames, table, chunk, history):
    images, states, targets = [], [], []
    for episode in episodes:
        rows = table[table.episode_index == episode].sort_values("frame_index")
        state = np.stack(rows["observation.state"].to_numpy()).astype(np.float32)
        action = np.stack(rows["action"].to_numpy()).astype(np.float32)
        i, s, t = episode_tensors(frames[episode], state, action, chunk, history)
        images.append(i); states.append(s); targets.append(t)
    return np.concatenate(images), np.concatenate(states), np.concatenate(targets)


def train(images, states, targets, *, chunk, history, epochs, batch_size, seed, device,
          residual=False, encoder="avgpool", validation=None, on_checkpoint=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = ChunkedBC(chunk, history, encoder=encoder).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    x_image = torch.from_numpy(images).float().div_(255.0)
    x_state = torch.from_numpy(states / SCALE * 2 - 1)
    if residual:
        y = torch.from_numpy(deltas(states, targets) / DELTA_SCALE)
    else:
        y = torch.from_numpy(targets / SCALE * 2 - 1)
    n = len(y)
    if validation is not None:
        v_image = torch.from_numpy(validation[0]).float().div_(255.0)
        v_state = torch.from_numpy(validation[1] / SCALE * 2 - 1)
        v_y = torch.from_numpy(deltas(validation[1], validation[2]) / DELTA_SCALE
                               if residual else validation[2] / SCALE * 2 - 1)
    history_loss, validation_loss = [], []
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
        history_loss.append(total / n)
        if validation is not None:
            policy.eval()
            with torch.no_grad():
                held = 0.0
                for start in range(0, len(v_y), batch_size):
                    cut = slice(start, start + batch_size)
                    held += float(F.mse_loss(
                        policy(v_image[cut].to(device), v_state[cut].to(device)),
                        v_y[cut].to(device), reduction="sum"))
                validation_loss.append(held / v_y.numel())
        if (epoch + 1) % 5 == 0 or epoch == 0:
            extra = f"  val_mse {validation_loss[-1]:.5f}" if validation_loss else ""
            print(f"    epoch {epoch + 1:3d}/{epochs}  "
                  f"train_mse {history_loss[-1]:.5f}{extra}", flush=True)
        if on_checkpoint is not None:
            on_checkpoint(epoch + 1, policy, history_loss[-1],
                          validation_loss[-1] if validation_loss else float("nan"))
    return policy, history_loss


@torch.no_grad()
def evaluate(policy, *, episodes, max_steps, device, image_size, chunk, history,
             residual=False, seed0=1000):
    import gym_pusht  # noqa: F401
    import gymnasium as gym
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    policy.eval()
    finals, maxima, successes = [], [], []
    for k in range(episodes):
        obs, info = env.reset(seed=seed0 + k)
        buffer_image, buffer_state = [], []
        best, ok, steps = 0.0, False, 0
        while steps < max_steps:
            pixels = cv2.resize(np.asarray(obs["pixels"]), (image_size, image_size),
                                interpolation=cv2.INTER_AREA)
            buffer_image.append(pixels.transpose(2, 0, 1).astype(np.float32) / 255.0)
            current = np.asarray(obs["agent_pos"], dtype=np.float32)
            buffer_state.append(current / SCALE * 2 - 1)
            while len(buffer_image) < history:
                buffer_image.insert(0, buffer_image[0]); buffer_state.insert(0, buffer_state[0])
            buffer_image, buffer_state = buffer_image[-history:], buffer_state[-history:]
            image = torch.from_numpy(np.concatenate(buffer_image))[None].to(device)
            state = torch.from_numpy(np.concatenate(buffer_state))[None].to(device)
            plan = policy(image, state)[0].cpu().numpy()
            terminated = truncated = False
            for step_action in plan:                       # execute the chunk open loop
                if residual:
                    target = current + step_action * DELTA_SCALE
                else:
                    target = (step_action + 1) / 2 * SCALE
                action = np.clip(target, 0, SCALE).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                best = max(best, float(info["coverage"]))
                ok |= bool(info["is_success"])
                steps += 1
                if terminated or truncated or steps >= max_steps:
                    break
            if terminated or truncated:
                break
        finals.append(float(info["coverage"])); maxima.append(best); successes.append(ok)
    env.close()
    return np.array(finals), np.array(maxima), np.array(successes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", nargs="+", required=True)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--history", type=int, default=2)
    parser.add_argument("--arch-name", default=None)
    parser.add_argument("--residual", action="store_true",
                        help="predict the displacement from the current position "
                             "instead of the absolute target, which removes the "
                             "hold-position shortcut")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--eval-episodes", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--encoder", choices=["avgpool", "spatial"], default="avgpool")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("results/pusht_arch.csv"))
    args = parser.parse_args()

    arch = args.arch_name or f"chunk{args.chunk}_hist{args.history}"
    table = load_table()
    cache = Path("data/processed/pusht_frame_cache") / f"{args.image_size}"
    records = []
    for subset_path in args.subsets:
        definition = json.loads(Path(subset_path).read_text())
        episodes = definition["episode_ids"]
        print(f"\n=== {arch} | {definition['name']} ({len(episodes)} episodes) ===", flush=True)
        frames = decode_frames(cache, set(episodes), table, args.image_size)
        images, states, targets = build(episodes, frames, table, args.chunk, args.history)
        baseline = identity_mse(states, targets)
        print(f"  {len(targets)} samples | obs {images.shape[1]}ch | target {targets.shape[1]}x2"
              f" | identity_mse {baseline:.5f}", flush=True)
        for seed in args.seeds:
            policy, curve = train(images, states, targets, chunk=args.chunk,
                                  history=args.history, epochs=args.epochs,
                                  batch_size=args.batch_size, seed=seed,
                                  device=args.device, residual=args.residual,
                                  encoder=args.encoder)
            # Put both modes on one axis before comparing them: a residual loss is
            # measured in DELTA_SCALE pixels, an absolute one in half-canvases.
            final = curve[-1] * (DELTA_SCALE * 2.0 / SCALE) ** 2 if args.residual else curve[-1]
            finals, maxima, successes = evaluate(
                policy, episodes=args.eval_episodes, max_steps=args.max_steps,
                device=args.device, image_size=args.image_size,
                chunk=args.chunk, history=args.history, residual=args.residual)
            records.append({
                "arch": arch, "chunk": args.chunk, "history": args.history,
                "residual": args.residual, "encoder": args.encoder,
                "subset": definition["name"], "seed": seed,
                "train_mse": final, "identity_mse": baseline,
                "skill": 1.0 - final / baseline, "epochs": args.epochs,
                "coverage_final_mean": finals.mean(), "coverage_final_std": finals.std(),
                "coverage_max_mean": maxima.mean(), "success_rate": successes.mean(),
            })
            print(f"  seed {seed} -> skill {1.0 - final / baseline:+.3f} | "
                  f"coverage final {finals.mean():.3f} | max {maxima.mean():.3f} | "
                  f"success {successes.mean():.2f}", flush=True)

    frame = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        frame = pd.concat([pd.read_csv(args.out), frame], ignore_index=True)
    frame.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
