"""Template: Transformer behavior cloning over observation histories.

Input: ``(batch, time, obs_dim)``. Output: one action per time step. The
training dataset should provide episode windows and a causal/padding mask when
windows have different lengths.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class TransformerBCPolicy(nn.Module):
    def __init__(self, obs_dim: int = 7, action_dim: int = 10,
                 d_model: int = 128, nhead: int = 4, num_layers: int = 3,
                 max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.obs_dim, self.action_dim = obs_dim, action_dim
        self.max_seq_len = max_seq_len
        self.input_projection = nn.Linear(obs_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.action_head = nn.Linear(d_model, action_dim)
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

    def forward(self, observations: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        length = observations.shape[1]
        if length > self.max_seq_len:
            raise ValueError(f"sequence length {length} exceeds max_seq_len={self.max_seq_len}")
        x = (observations - self.obs_mean) / self.obs_std
        x = self.input_projection(x) + self.position[:, :length]
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=x.device) if causal else None
        normalized_actions = self.action_head(self.encoder(x, mask=mask))
        return normalized_actions * self.action_std + self.action_mean

    def loss(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        predicted = (self.forward(observations) - self.action_mean) / self.action_std
        target = (actions - self.action_mean) / self.action_std
        return nn.functional.mse_loss(predicted, target)

    @torch.no_grad()
    def predict(self, history: np.ndarray) -> np.ndarray:
        """Return the action for the final observation in a history window."""
        self.eval()
        x = torch.as_tensor(np.asarray(history, dtype=np.float32)).unsqueeze(0)
        return self(x)[0, -1].cpu().numpy()
