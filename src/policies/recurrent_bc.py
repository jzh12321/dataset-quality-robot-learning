"""Template: GRU behavior cloning from a history of proprioceptive states.

Input to forward: ``(batch, time, obs_dim)``; output predicts an action at
each time step. predict() consumes one episode prefix and returns its final
step action. Dataset windows and padding/masking belong in the training code.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class RecurrentBCPolicy(nn.Module):
    def __init__(self, obs_dim: int = 7, action_dim: int = 10,
                 hidden_size: int = 256, num_layers: int = 1,
                 dropout: float = 0.0):
        super().__init__()
        self.obs_dim, self.action_dim = obs_dim, action_dim
        self.gru = nn.GRU(obs_dim, hidden_size, num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.action_head = nn.Linear(hidden_size, action_dim)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

    def fit_normalizer(self, observations: np.ndarray, actions: np.ndarray) -> None:
        """Fit statistics using training frames only."""
        self.obs_mean.copy_(torch.as_tensor(observations.mean(0), dtype=torch.float32))
        self.obs_std.copy_(torch.as_tensor(observations.std(0) + 1e-6, dtype=torch.float32))
        self.action_mean.copy_(torch.as_tensor(actions.mean(0), dtype=torch.float32))
        self.action_std.copy_(torch.as_tensor(actions.std(0) + 1e-6, dtype=torch.float32))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        normalized = (observations - self.obs_mean) / self.obs_std
        features, _ = self.gru(normalized)
        return self.action_head(features) * self.action_std + self.action_mean

    def loss(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """MSE over valid time steps; add a mask if batches are padded."""
        predicted = (self.forward(observations) - self.action_mean) / self.action_std
        target = (actions - self.action_mean) / self.action_std
        return nn.functional.mse_loss(predicted, target)

    @torch.no_grad()
    def predict(self, history: np.ndarray) -> np.ndarray:
        """Return the final action from history shaped ``(time, obs_dim)``."""
        self.eval()
        x = torch.as_tensor(np.asarray(history, dtype=np.float32)).unsqueeze(0)
        return self(x)[0, -1].cpu().numpy()
