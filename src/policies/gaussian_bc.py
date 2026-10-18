"""Template: Gaussian behavior cloning for continuous action targets.

Input: one normalized HYDRA observation, shape ``(batch, obs_dim)``.
Output distribution: diagonal Gaussian over the normalized action target.
Training uses negative log likelihood; deterministic rollout uses its mean.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianBCPolicy(nn.Module):
    def __init__(self, obs_dim: int = 7, action_dim: int = 10,
                 hidden_sizes: tuple[int, ...] = (256, 256),
                 min_log_std: float = -5.0, max_log_std: float = 2.0):
        super().__init__()
        layers: list[nn.Module] = []
        width = obs_dim
        for hidden in hidden_sizes:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        self.backbone = nn.Sequential(*layers)
        self.mean_head = nn.Linear(width, action_dim)
        self.log_std_head = nn.Linear(width, action_dim)
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std

        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

    def fit_normalizer(self, observations: np.ndarray, actions: np.ndarray) -> None:
        """Fit statistics on the training split only."""
        self.obs_mean.copy_(torch.as_tensor(observations.mean(0), dtype=torch.float32))
        self.obs_std.copy_(torch.as_tensor(observations.std(0) + 1e-6, dtype=torch.float32))
        self.action_mean.copy_(torch.as_tensor(actions.mean(0), dtype=torch.float32))
        self.action_std.copy_(torch.as_tensor(actions.std(0) + 1e-6, dtype=torch.float32))

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone((observations - self.obs_mean) / self.obs_std)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features).clamp(self.min_log_std, self.max_log_std)
        return mean, log_std

    def loss(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Diagonal Gaussian negative log likelihood in normalized action space."""
        target = (actions - self.action_mean) / self.action_std
        mean, log_std = self(observations)
        return (0.5 * ((target - mean) / log_std.exp()).square() + log_std).mean()

    @torch.no_grad()
    def predict(self, observation: np.ndarray) -> np.ndarray:
        """Return the raw action corresponding to the distribution mean."""
        self.eval()
        x = torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
        mean, _ = self(x)
        action = mean * self.action_std + self.action_mean
        return action.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def sample(self, observation: np.ndarray) -> np.ndarray:
        """Sample a raw action; use predict() for repeatable evaluation."""
        x = torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
        mean, log_std = self(x)
        action = (mean + log_std.exp() * torch.randn_like(mean)) * self.action_std + self.action_mean
        return action.squeeze(0).cpu().numpy()
