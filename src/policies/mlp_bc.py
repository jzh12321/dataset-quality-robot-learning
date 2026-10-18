"""Baseline behavior-cloning policy: a plain MLP over a single observation.

    observation (7,) -> MLP -> target (10,)

where the observation is HYDRA's state minus its dead dimension, and the target
is ``[position delta (3), relative rotation 6-D (6), gripper (1)]``. See
``src.data.hydra_schema`` for why those shapes and not the raw 8 and 7:

* state dim 6 is a constant 0 across all 358234 frames, so it is dropped;
* the raw ``action`` is a *command* tracked at only 39-61% per axis, so the
  position target is taken from the state difference (what actually happened)
  rather than from the action;
* orientation is learned as a relative rotation in the continuous 6-D form,
  because roll is bimodal at +/-pi and regressing the raw angle would have the
  network average the two modes to 0 -- the opposite rotation.

Predicting a *delta* rather than the next absolute pose is deliberate too: with
the current pose in the input, an absolute target lets the network score well by
echoing its input and standing still. ``scripts/05_train_policy.py`` reports a
"stay put" baseline so that failure is visible rather than flattering.

Deliberately the simplest thing that can work, so it is a fair *baseline* to
compare subsets against: no history, no chunking, no augmentation. Every
difference in downstream performance should then be attributable to the
training subset, not to policy tricks.

It is also, by construction, **blind**: HYDRA records no object poses, so a
proprioception-only policy cannot know where the cup or the bread is and can at
best reproduce an average trajectory. Vision is what makes these tasks solvable
-- see the README.

Normalization statistics are stored as buffers on the module, so a loaded
checkpoint maps raw observations to raw actions with no external state --
`policy(obs_raw) -> action_raw` is all the rollout needs.

The first upgrades worth trying, in order: frame stacking (2-4 observations),
action chunking, then a bigger backbone. Each one weakens the "policy is held
constant" property, so change one at a time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import hydra_schema

LOSSES = {"mse": F.mse_loss, "l1": F.l1_loss}


class MLPPolicy(nn.Module):
    """MLP behavior-cloning policy with built-in (de)normalization."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, ...] = (256, 256),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_sizes = tuple(hidden_sizes)

        layers: list[nn.Module] = []
        prev = obs_dim
        for width in hidden_sizes:
            layers += [nn.Linear(prev, width), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = width
        layers.append(nn.Linear(prev, action_dim))
        self.net = nn.Sequential(*layers)

        # Identity normalization until fit_normalizer() is called.
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

    # -- normalization ----------------------------------------------------
    def fit_normalizer(self, obs: np.ndarray, actions: np.ndarray, eps: float = 1e-6):
        """Set normalization from the TRAINING split only (never validation)."""
        self.obs_mean.copy_(torch.as_tensor(obs.mean(0), dtype=torch.float32))
        self.obs_std.copy_(
            torch.as_tensor(obs.std(0) + eps, dtype=torch.float32)
        )
        self.action_mean.copy_(torch.as_tensor(actions.mean(0), dtype=torch.float32))
        self.action_std.copy_(
            torch.as_tensor(actions.std(0) + eps, dtype=torch.float32)
        )

    def normalize_obs(self, obs):
        return (obs - self.obs_mean) / self.obs_std

    def normalize_action(self, action):
        return (action - self.action_mean) / self.action_std

    # -- forward ----------------------------------------------------------
    def forward(self, obs):
        """Raw observation -> raw action. This is what rollout calls."""
        return self.net(self.normalize_obs(obs)) * self.action_std + self.action_mean

    def loss(self, obs, action, kind: str = "mse"):
        """Supervised loss, computed in NORMALIZED action space.

        Normalized space matters: the gripper dimension and the translation
        dimensions have very different scales, and an unnormalized MSE would
        let whichever dimension happens to be largest dominate the gradient.
        """
        if kind not in LOSSES:
            raise ValueError(f"loss must be one of {sorted(LOSSES)}, got {kind!r}")
        predicted = self.net(self.normalize_obs(obs))
        return LOSSES[kind](predicted, self.normalize_action(action))

    @torch.no_grad()
    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Single raw observation (obs_dim,) -> raw action (action_dim,)."""
        self.eval()
        tensor = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        return self(tensor).squeeze(0).cpu().numpy()


# -- episode-level dataset assembly ---------------------------------------
def frames_from_episodes(episodes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Flatten episodes into (N, OBS_DIM) observations / (N, TARGET_DIM) targets.

    Delegates the layout to `hydra_schema.episode_pairs`, which drops the dead
    state dimension and builds the delta-pose target.
    """
    obs_parts, target_parts = [], []
    for episode in episodes:
        observations, targets = hydra_schema.episode_pairs(episode)
        if len(observations):
            obs_parts.append(observations)
            target_parts.append(targets)
    if not obs_parts:
        return (
            np.empty((0, hydra_schema.OBS_DIM), np.float32),
            np.empty((0, hydra_schema.TARGET_DIM), np.float32),
        )
    return (
        np.concatenate(obs_parts).astype(np.float32),
        np.concatenate(target_parts).astype(np.float32),
    )


def stay_put_baseline(targets: np.ndarray) -> dict:
    """Error of the do-nothing policy: zero motion, gripper held at its mean.

    A BC policy that cannot beat this has learned nothing useful, which is easy
    to miss when the loss curve looks healthy.
    """
    prediction = np.zeros_like(targets)
    prediction[:, 3:9] = np.array([1, 0, 0, 0, 1, 0], dtype=targets.dtype)  # identity 6-D
    prediction[:, 9] = targets[:, 9].mean()
    return {
        "position_l1_m": float(np.abs(targets[:, :3] - prediction[:, :3]).mean()),
        "position_rmse_m": float(
            np.sqrt(((targets[:, :3] - prediction[:, :3]) ** 2).mean())
        ),
    }


def split_episodes(episodes: list[dict], val_fraction: float, seed: int):
    """Hold out whole EPISODES, never individual frames.

    Consecutive frames at 10 Hz are near-duplicates, so a random frame split
    would put near-copies of validation frames into training and report a
    validation loss that is far too optimistic.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    n_val = int(round(len(episodes) * val_fraction))
    if val_fraction > 0 and n_val == 0:
        n_val = 1
    if n_val >= len(episodes):
        raise ValueError(
            f"val_fraction={val_fraction} would hold out all {len(episodes)} episodes"
        )
    order = np.random.default_rng(seed).permutation(len(episodes))
    val_idx, train_idx = order[:n_val], order[n_val:]
    return [episodes[i] for i in train_idx], [episodes[i] for i in val_idx]


# -- training -------------------------------------------------------------
def train_bc(
    policy: MLPPolicy,
    train_obs: np.ndarray,
    train_actions: np.ndarray,
    val_obs: np.ndarray | None = None,
    val_actions: np.ndarray | None = None,
    *,
    epochs: int = 150,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    loss_kind: str = "mse",
    seed: int = 0,
    device: str = "cpu",
    log_every: int = 1,
    verbose: bool = True,
) -> list[dict]:
    """Fit `policy` and return one log record per epoch."""
    torch.manual_seed(seed)
    policy.to(device)

    x = torch.as_tensor(train_obs, device=device)
    y = torch.as_tensor(train_actions, device=device)
    has_val = val_obs is not None and len(val_obs) > 0
    if has_val:
        xv = torch.as_tensor(val_obs, device=device)
        yv = torch.as_tensor(val_actions, device=device)

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)

    history = []
    best_state = None
    best_score = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        policy.train()
        order = torch.randperm(len(x), generator=generator).to(device)
        total, n_batches = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            loss = policy.loss(x[batch], y[batch], kind=loss_kind)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
            n_batches += 1

        record = {"epoch": epoch, "train_loss": total / max(n_batches, 1)}
        if has_val:
            policy.eval()
            with torch.no_grad():
                record["val_loss"] = float(policy.loss(xv, yv, kind=loss_kind))
                # Reported in raw action units -- comparable across runs and
                # interpretable next to the action ranges printed by
                # hydra_loader.describe_action_space().
                residual = (policy(xv) - yv).abs()
                record["val_l1_raw"] = float(residual.mean())
                # Position error in metres -- directly comparable to the
                # stay-put baseline and to the mm figures rollout reports.
                record["val_position_l1_m"] = float(residual[:, :3].mean())
            score = record["val_loss"]
        else:
            score = record["train_loss"]
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in policy.state_dict().items()
            }
        history.append(record)

        if verbose and (epoch % log_every == 0 or epoch == epochs):
            parts = [f"epoch {epoch:4d}/{epochs}", f"train {record['train_loss']:.6f}"]
            if has_val:
                parts += [
                    f"val {record['val_loss']:.6f}",
                    f"pos_L1 {record['val_position_l1_m'] * 1000:.3f}mm",
                ]
            print("  " + " | ".join(parts), flush=True)

    if best_state is not None:
        policy.load_state_dict(best_state)
    for record in history:
        record["is_best"] = record["epoch"] == best_epoch
    return history


# -- checkpoints ----------------------------------------------------------
def save_checkpoint(path, policy: MLPPolicy, metadata: dict) -> Path:
    """Weights + architecture + everything needed to reproduce the run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "architecture": {
                "obs_dim": policy.obs_dim,
                "action_dim": policy.action_dim,
                "hidden_sizes": list(policy.hidden_sizes),
            },
            "metadata": metadata,
        },
        path,
    )
    return path


def load_checkpoint(path, device: str = "cpu") -> tuple[MLPPolicy, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("model_type") == "vision":
        from src.policies.vision_bc import VisionBCPolicy

        architecture = checkpoint["architecture"]
        policy = VisionBCPolicy(**architecture)
        policy.load_state_dict(checkpoint["state_dict"])
        policy.to(device).eval()
        return policy, checkpoint.get("metadata", {})
    architecture = checkpoint["architecture"]
    policy = MLPPolicy(
        obs_dim=architecture["obs_dim"],
        action_dim=architecture["action_dim"],
        hidden_sizes=tuple(architecture["hidden_sizes"]),
    )
    policy.load_state_dict(checkpoint["state_dict"])
    policy.to(device).eval()
    return policy, checkpoint.get("metadata", {})
