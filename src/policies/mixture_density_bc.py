"""Template: mixture-density behavior cloning for multimodal actions.

Each observation predicts categorical mixture weights and a diagonal Gaussian
for each component. The loss is the negative log likelihood of the target
under the full mixture, not an MSE against one selected component.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MixtureDensityBCPolicy(nn.Module):
    def __init__(self, obs_dim: int = 7, action_dim: int = 10, mixtures: int = 5,
                 hidden_sizes: tuple[int, ...] = (256, 256),
                 min_log_std: float = -5.0, max_log_std: float = 2.0):
        super().__init__()
        layers: list[nn.Module] = []
        width = obs_dim
        for hidden in hidden_sizes:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        self.backbone = nn.Sequential(*layers)
        self.logits_head = nn.Linear(width, mixtures)
        self.means_head = nn.Linear(width, mixtures * action_dim)
        self.log_stds_head = nn.Linear(width, mixtures * action_dim)
        self.mixtures, self.action_dim = mixtures, action_dim
        self.min_log_std, self.max_log_std = min_log_std, max_log_std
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

    def forward(self, observations: torch.Tensor):
        features = self.backbone((observations - self.obs_mean) / self.obs_std)
        batch = observations.shape[0]
        logits = self.logits_head(features)
        means = self.means_head(features).view(batch, self.mixtures, self.action_dim)
        log_stds = self.log_stds_head(features).view(batch, self.mixtures, self.action_dim)
        return logits, means, log_stds.clamp(self.min_log_std, self.max_log_std)

    def loss(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Mixture negative log likelihood in normalized action space."""
        target = ((actions - self.action_mean) / self.action_std).unsqueeze(1)
        logits, means, log_stds = self(observations)
        log_component = -0.5 * (
            ((target - means) / log_stds.exp()).square()
            + 2 * log_stds + np.log(2 * np.pi)
        ).sum(dim=-1)
        return -torch.logsumexp(F.log_softmax(logits, dim=-1) + log_component, dim=-1).mean()

    @torch.no_grad()
    def predict(self, observation: np.ndarray) -> np.ndarray:
        """Return the mean of the most likely component (deterministic choice)."""
        self.eval()
        x = torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
        logits, means, _ = self(x)
        component = logits.argmax(dim=-1).item()
        raw = means[0, component] * self.action_std + self.action_mean
        return raw.cpu().numpy()

    @torch.no_grad()
    def sample(self, observation: np.ndarray) -> np.ndarray:
        """Sample a component and action from the predicted mixture."""
        x = torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
        logits, means, log_stds = self(x)
        component = torch.distributions.Categorical(logits=logits).sample().item()
        action = means[0, component] + log_stds[0, component].exp() * torch.randn_like(means[0, component])
        return (action * self.action_std + self.action_mean).cpu().numpy()
