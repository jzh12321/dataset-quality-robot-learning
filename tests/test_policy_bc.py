"""Tests for the baseline BC policy.

Run with `pytest` from the repository root.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.policies.mlp_bc import (
    MLPPolicy,
    frames_from_episodes,
    load_checkpoint,
    save_checkpoint,
    split_episodes,
    train_bc,
)


def _toy_data(n=400, obs_dim=8, action_dim=7, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, obs_dim)).astype(np.float32)
    weight = rng.normal(size=(obs_dim, action_dim)).astype(np.float32)
    return obs, (obs @ weight).astype(np.float32)


def test_forward_maps_raw_obs_to_raw_action_scale():
    """The module must denormalize on the way out, or rollout gets z-scores."""
    obs, actions = _toy_data()
    policy = MLPPolicy(8, 7)
    policy.fit_normalizer(obs, actions)
    predicted = policy(torch.as_tensor(obs))
    # An untrained net outputs ~0 in normalized space, which must come back out
    # at roughly the action mean -- not at 0.
    assert np.allclose(
        predicted.detach().numpy().mean(0), actions.mean(0), atol=0.5 * actions.std()
    )


def test_training_reduces_loss():
    obs, actions = _toy_data()
    policy = MLPPolicy(8, 7, hidden_sizes=(64, 64))
    policy.fit_normalizer(obs, actions)
    history = train_bc(policy, obs, actions, epochs=30, seed=0, verbose=False)
    assert history[-1]["train_loss"] < 0.25 * history[0]["train_loss"]


@pytest.mark.parametrize("loss_kind", ["mse", "l1"])
def test_both_losses_train(loss_kind):
    obs, actions = _toy_data()
    policy = MLPPolicy(8, 7, hidden_sizes=(64, 64))
    policy.fit_normalizer(obs, actions)
    history = train_bc(
        policy, obs, actions, epochs=20, loss_kind=loss_kind, seed=0, verbose=False
    )
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_unknown_loss_is_rejected():
    policy = MLPPolicy(8, 7)
    with pytest.raises(ValueError, match="loss must be one of"):
        policy.loss(torch.zeros(2, 8), torch.zeros(2, 7), kind="huber")


def test_checkpoint_round_trip(tmp_path):
    """A reloaded policy must predict identically, normalizer included."""
    obs, actions = _toy_data()
    policy = MLPPolicy(8, 7, hidden_sizes=(32,))
    policy.fit_normalizer(obs, actions)
    train_bc(policy, obs, actions, epochs=5, seed=0, verbose=False)

    path = save_checkpoint(tmp_path / "policy.pt", policy, {"run_id": "test"})
    reloaded, metadata = load_checkpoint(path)

    assert metadata["run_id"] == "test"
    np.testing.assert_allclose(
        policy.predict(obs[0]), reloaded.predict(obs[0]), rtol=1e-6
    )


def test_split_is_by_episode_not_by_frame():
    """No episode may appear in both splits -- 10 Hz frames are near-duplicates."""
    episodes = [
        {"episode_id": i, "state": np.zeros((10, 8), np.float32),
         "action": np.zeros((10, 7), np.float32)}
        for i in range(10)
    ]
    train, val = split_episodes(episodes, val_fraction=0.2, seed=0)
    train_ids = {e["episode_id"] for e in train}
    val_ids = {e["episode_id"] for e in val}
    assert len(val_ids) == 2
    assert not (train_ids & val_ids)
    assert train_ids | val_ids == set(range(10))


def test_split_refuses_to_hold_out_everything():
    episodes = [{"episode_id": 0, "state": np.zeros((5, 8)), "action": np.zeros((5, 7))}]
    with pytest.raises(ValueError, match="would hold out all"):
        split_episodes(episodes, val_fraction=0.9, seed=0)


def test_frames_trim_state_action_length_mismatch():
    """N frames give N-1 transitions: the target needs state[t+1]."""
    episodes = [
        {"episode_id": 0,
         "state": np.zeros((10, 8), np.float32),
         "action": np.zeros((9, 7), np.float32)}
    ]
    obs, targets = frames_from_episodes(episodes)
    assert len(obs) == len(targets) == 8   # min(10, 9) - 1


def test_frames_have_schema_shapes():
    from src.data import hydra_schema

    rng = np.random.default_rng(0)
    episodes = [
        {"episode_id": i,
         "state": rng.normal(size=(15, 8)).astype(np.float32),
         "action": rng.normal(size=(15, 7)).astype(np.float32)}
        for i in range(3)
    ]
    obs, targets = frames_from_episodes(episodes)
    assert obs.shape == (3 * 14, hydra_schema.OBS_DIM)
    assert targets.shape == (3 * 14, hydra_schema.TARGET_DIM)


def test_stay_put_baseline_is_zero_when_nothing_moves():
    from src.policies.mlp_bc import stay_put_baseline

    targets = np.zeros((10, 10), dtype=np.float32)
    targets[:, 3:9] = [1, 0, 0, 0, 1, 0]
    assert stay_put_baseline(targets)["position_l1_m"] == pytest.approx(0.0)
