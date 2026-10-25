"""Two-camera behavior cloning with proprioception fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class _ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        )

    def forward(self, image):
        return self.net(image)


class VisionBCPolicy(nn.Module):
    """Main RGB + wrist RGB + 7-D state -> 10-D relative-pose target."""

    def __init__(self, action_dim=10, state_dim=7, hidden_sizes=(512, 256), dropout=0.1,
                 normalization="none"):
        super().__init__()
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.hidden_sizes = tuple(int(x) for x in hidden_sizes)
        self.dropout = float(dropout)
        if normalization not in ("none", "layernorm", "batchnorm"):
            raise ValueError("normalization must be none, layernorm, or batchnorm")
        self.normalization = normalization
        self.main_encoder = _ImageEncoder()
        self.wrist_encoder = _ImageEncoder()
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU())
        layers = []
        prev = 128 * 2 * 2 * 2 + 64
        for width in self.hidden_sizes:
            layers.append(nn.Linear(prev, width))
            if normalization == "layernorm":
                layers.append(nn.LayerNorm(width))
            elif normalization == "batchnorm":
                layers.append(nn.BatchNorm1d(width))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = width
        layers.append(nn.Linear(prev, action_dim))
        self.head = nn.Sequential(*layers)
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

    def fit_normalizer(self, states: np.ndarray, targets: np.ndarray, eps=1e-6):
        self.state_mean.copy_(torch.as_tensor(states.mean(0), dtype=torch.float32))
        self.state_std.copy_(torch.as_tensor(states.std(0) + eps, dtype=torch.float32))
        self.action_mean.copy_(torch.as_tensor(targets.mean(0), dtype=torch.float32))
        self.action_std.copy_(torch.as_tensor(targets.std(0) + eps, dtype=torch.float32))

    def forward(self, main, wrist, state):
        state = (state - self.state_mean) / self.state_std
        features = torch.cat((
            self.main_encoder(main), self.wrist_encoder(wrist), self.state_encoder(state)
        ), dim=1)
        return self.head(features) * self.action_std + self.action_mean

    def loss(self, main, wrist, state, target, kind="mse"):
        prediction = self(main, wrist, state)
        prediction = (prediction - self.action_mean) / self.action_std
        target = (target - self.action_mean) / self.action_std
        if kind == "mse":
            return F.mse_loss(prediction, target)
        if kind == "l1":
            return F.l1_loss(prediction, target)
        raise ValueError(f"loss must be 'mse' or 'l1', got {kind!r}")

    @torch.no_grad()
    def predict(self, main, wrist, state):
        """Accept RGB HWC uint8/float arrays and a raw state; return raw target."""
        self.eval()
        def image_tensor(value):
            value = np.asarray(value)
            if value.ndim == 3 and value.shape[-1] == 3:
                value = value.transpose(2, 0, 1)
            tensor = torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32)
            if tensor.max() > 1:
                tensor = tensor / 255.0
            return tensor.unsqueeze(0)
        device = self.state_mean.device
        main_t, wrist_t = image_tensor(main).to(device), image_tensor(wrist).to(device)
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32), device=device).reshape(1, -1)
        return self(main_t, wrist_t, state_t).squeeze(0).cpu().numpy()


def _augment_color(main, wrist, strength):
    """Apply mild, shared per-example brightness/contrast changes to both views."""
    if strength <= 0:
        return main, wrist
    batch = main.shape[0]
    device = main.device
    brightness = 1.0 + (torch.rand(batch, 1, 1, 1, device=device) * 2 - 1) * strength
    contrast = 1.0 + (torch.rand(batch, 1, 1, 1, device=device) * 2 - 1) * strength

    def transform(image):
        mean = image.mean(dim=(-2, -1), keepdim=True)
        return ((image - mean) * contrast + mean).mul(brightness).clamp_(0.0, 1.0)

    return transform(main), transform(wrist)


def _epoch(policy, dataset, *, batch_size, device, optimizer=None, loss_kind="mse",
           color_jitter=0.0):
    training = optimizer is not None
    policy.train(training)
    has_batchnorm = any(isinstance(layer, nn.BatchNorm1d) for layer in policy.modules())
    drop_singleton_batch = (
        training and has_batchnorm and len(dataset) % batch_size == 1
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=0,
                        drop_last=drop_singleton_batch)
    total, count, position_error = 0.0, 0, 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (main, wrist, state, target) in enumerate(loader, start=1):
            main, wrist, state, target = [x.to(device) for x in (main, wrist, state, target)]
            if training and color_jitter:
                main, wrist = _augment_color(main, wrist, color_jitter)
            # Reuse one forward pass for both the optimization loss and the
            # position diagnostic; evaluating the image encoders twice per
            # batch unnecessarily doubled the dominant compute cost.
            pred = policy(main, wrist, state)
            pred_normalized = (pred - policy.action_mean) / policy.action_std
            target_normalized = (target - policy.action_mean) / policy.action_std
            if loss_kind == "mse":
                loss = F.mse_loss(pred_normalized, target_normalized)
            elif loss_kind == "l1":
                loss = F.l1_loss(pred_normalized, target_normalized)
            else:
                raise ValueError(f"loss must be 'mse' or 'l1', got {loss_kind!r}")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            batch_n = len(main)
            total += float(loss.detach()) * batch_n
            count += batch_n
            position_error += float((pred[:, :3] - target[:, :3]).abs().mean().detach()) * batch_n
            if training and batch_index % max(1, len(loader) // 10) == 0:
                print(
                    f"    batch {batch_index:4d}/{len(loader)} "
                    f"({100.0 * batch_index / len(loader):.0f}%)",
                    flush=True,
                )
    return total / max(count, 1), position_error / max(count, 1)


def train_vision_bc(
    policy, train_dataset, val_dataset=None, *, epochs=100, batch_size=64,
    learning_rate=1e-4, weight_decay=1e-4, loss_kind="mse", seed=0,
    device="cpu", log_every=1, verbose=True, patience=None, min_delta=0.0,
    color_jitter=0.0, series_name="training", series_index=1, series_total=1,
):
    """Train on on-demand camera batches; return per-epoch metrics."""
    torch.manual_seed(seed)
    policy.to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history = []
    best_state = None
    best_score = float("inf")
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        train_loss, _ = _epoch(policy, train_dataset, batch_size=batch_size,
                               device=device, optimizer=optimizer, loss_kind=loss_kind,
                               color_jitter=color_jitter)
        record = {"epoch": epoch, "train_loss": train_loss}
        if val_dataset is not None and len(val_dataset):
            val_loss, pos_l1 = _epoch(policy, val_dataset, batch_size=batch_size,
                                      device=device, loss_kind=loss_kind)
            record.update(val_loss=val_loss, val_position_l1_m=pos_l1)
            score = val_loss
        else:
            score = train_loss
        if score < best_score - min_delta:
            best_score = score
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in policy.state_dict().items()
            }
        else:
            stale_epochs += 1
        history.append(record)
        if verbose and (epoch % log_every == 0 or epoch == epochs):
            total_fraction = ((series_index - 1) + epoch / epochs) / series_total
            width = 20
            filled = min(width, int(total_fraction * width))
            bar = "#" * filled + "-" * (width - filled)
            msg = (f"  [{bar}] {total_fraction * 100:5.1f}% {series_name} "
                   f"run {series_index}/{series_total} | epoch {epoch:4d}/{epochs} "
                   f"| train {train_loss:.6f}")
            if "val_loss" in record:
                msg += f" | val {record['val_loss']:.6f} | pos_L1 {record['val_position_l1_m']*1000:.3f}mm"
            print(msg, flush=True)
        if patience is not None and stale_epochs >= patience:
            if verbose:
                print(
                    f"  early stopping at epoch {epoch}; "
                    f"best validation epoch was {best_epoch}",
                    flush=True,
                )
            break
    if best_state is not None:
        policy.load_state_dict(best_state)
    for record in history:
        record["is_best"] = record["epoch"] == best_epoch
    if verbose:
        completed_fraction = series_index / series_total
        width = 20
        filled = min(width, int(completed_fraction * width))
        bar = "#" * filled + "-" * (width - filled)
        print(
            f"  [{bar}] {completed_fraction * 100:5.1f}% {series_name} "
            f"run {series_index}/{series_total} complete "
            f"({len(history)}/{epochs} epochs)",
            flush=True,
        )
    return history


def save_vision_checkpoint(path, policy, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_type": "vision",
        "state_dict": policy.state_dict(),
        "architecture": {
            "action_dim": policy.action_dim,
            "state_dim": policy.state_dim,
            "hidden_sizes": list(policy.hidden_sizes),
            "dropout": policy.dropout,
            "normalization": policy.normalization,
        },
        "metadata": metadata,
    }, path)
    return path


def load_vision_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    architecture = checkpoint["architecture"]
    policy = VisionBCPolicy(**architecture)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.to(device).eval()
    return policy, checkpoint.get("metadata", {})
