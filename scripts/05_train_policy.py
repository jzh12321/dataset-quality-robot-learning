#!/usr/bin/env python3
"""Stage 05 -- train a baseline BC policy (MLP) on one subset.

    python scripts/05_train_policy.py --describe-actions          # inspect first
    python scripts/05_train_policy.py --task 0 --episodes 30      # make + train
    python scripts/05_train_policy.py --subset data/subsets/coffee/xyz.json

Training always runs against a subset *definition file*. When you pass
--task/--episodes/--seed instead of --subset, one is created and saved first, so
there is never a trained policy whose episode list was not written down --
that is what lets stage 04 characterize exactly what stage 05 trained on.

The policy maps a 7-D observation to a 10-D delta-pose target; see
``src.data.hydra_schema`` for why those are not HYDRA's raw 8 and 7.

Writes results/policies/<run_id>/: policy.pt, config.json, subset.json,
train_log.csv. The checkpoint carries its own normalization statistics, so
rollout needs nothing but the file.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import hydra_loader as loader
from src.policies.mlp_bc import (
    MLPPolicy,
    frames_from_episodes,
    save_checkpoint,
    split_episodes,
    stay_put_baseline,
    train_bc,
)

DEFAULTS = {
    "hidden_sizes": [256, 256],
    "dropout": 0.0,
    "epochs": 50,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "loss": "mse",
    "val_fraction": 0.2,
    "action_mode": "delta",
}

TASK_DIRS = {0: "coffee", 1: "sorting", 2: "toast"}


def load_config(path: Path | None) -> dict:
    config = dict(DEFAULTS)
    if path is None:
        return config
    text = Path(path).read_text()
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("pip install pyyaml to read .yaml configs") from exc
        loaded = yaml.safe_load(text) or {}
    else:
        loaded = json.loads(text)
    unknown = set(loaded) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys {sorted(unknown)} in {path}")
    config.update(loaded)
    return config


def make_subset_definition(index, task, n_episodes, seed) -> dict:
    """Pick n episodes at random from `task` and describe the choice."""
    pool = index if task is None else index[index["task_index"] == task]
    if len(pool) == 0:
        available = sorted(index["task_index"].unique().tolist())
        raise ValueError(f"No episodes for task {task}. Available: {available}")
    if n_episodes > len(pool):
        raise ValueError(f"Requested {n_episodes} episodes, task {task} has {len(pool)}")
    chosen = pool.sample(n=n_episodes, random_state=seed)
    task_name = TASK_DIRS.get(task, "all" if task is None else f"task{task}")
    return {
        "name": f"{task_name}_random_n{n_episodes}_seed{seed}",
        "task": task_name,
        "task_index": task,
        "selection_method": "random",
        "seed": seed,
        "num_episodes": int(n_episodes),
        "episode_ids": sorted(int(e) for e in chosen["episode_id"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/raw/stanford_hydra_dataset",
                        help="raw dataset dir, or hf://datasets/lerobot/stanford_hydra_dataset")
    parser.add_argument("--subset", type=Path, help="existing subset definition JSON")
    parser.add_argument("--task", type=int, default=0, help="task_index to sample from")
    parser.add_argument("--episodes", type=int, default=30, help="episodes in the subset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=Path("configs/policy/mlp_bc.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/policies"))
    parser.add_argument("--subset-dir", type=Path, default=Path("data/subsets"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--describe-actions", action="store_true",
                        help="print action-space diagnostics and exit")
    args = parser.parse_args()

    config = load_config(args.config if args.config and args.config.exists() else None)

    print(f"Loading frames from {args.source} ...", flush=True)
    frames = loader.load_frames(args.source)
    index = loader.build_episode_index(frames)
    print(f"  {len(frames)} frames across {len(index)} episodes", flush=True)

    if args.describe_actions:
        print("\n=== action-space diagnostics ===")
        for key, value in loader.describe_action_space(frames).items():
            print(f"  {key:24} {value}")
        print("\nSet `action_mode` in the policy config from `suggested_action_mode`.")
        print("This decides how rollout converts an action into an EEF target;")
        print("getting it wrong makes every rollout meaningless rather than bad.")
        return

    # -- subset definition is the contract between stages -----------------
    if args.subset:
        definition = json.loads(args.subset.read_text())
        subset_path = args.subset
        print(f"Using subset {definition['name']} ({len(definition['episode_ids'])} episodes)")
    else:
        definition = make_subset_definition(index, args.task, args.episodes, args.seed)
        subset_path = args.subset_dir / definition["task"] / f"{definition['name']}.json"
        subset_path.parent.mkdir(parents=True, exist_ok=True)
        subset_path.write_text(json.dumps(definition, indent=2) + "\n")
        print(f"Wrote subset definition -> {subset_path}")

    episode_ids = definition["episode_ids"]
    episodes = loader.load_episodes(frames, episode_ids)
    train_eps, val_eps = split_episodes(episodes, config["val_fraction"], args.seed)
    print(f"  split by episode: {len(train_eps)} train / {len(val_eps)} val")

    train_obs, train_act = frames_from_episodes(train_eps)
    val_obs, val_act = (
        frames_from_episodes(val_eps) if val_eps else (np.empty((0, 0)), np.empty((0, 0)))
    )
    print(f"  {len(train_obs)} train frames, {len(val_obs)} val frames")

    policy = MLPPolicy(
        obs_dim=train_obs.shape[1],
        action_dim=train_act.shape[1],
        hidden_sizes=tuple(config["hidden_sizes"]),
        dropout=config["dropout"],
    )
    policy.fit_normalizer(train_obs, train_act)  # training split only
    print(f"  policy: obs {train_obs.shape[1]} -> {config['hidden_sizes']} -> "
          f"target {train_act.shape[1]} | loss={config['loss']}")

    # A policy that cannot beat "stand still" has learned nothing, which the
    # loss curve alone will not tell you.
    baseline = stay_put_baseline(val_act if len(val_act) else train_act)
    print(f"  stay-put baseline: position L1 = {baseline['position_l1_m']*1000:.3f} mm/step")

    history = train_bc(
        policy, train_obs, train_act,
        val_obs if len(val_obs) else None, val_act if len(val_act) else None,
        epochs=config["epochs"], batch_size=config["batch_size"],
        learning_rate=config["learning_rate"], weight_decay=config["weight_decay"],
        loss_kind=config["loss"], seed=args.seed, device=args.device,
        log_every=max(1, config["epochs"] // 10),
    )

    # -- save everything needed to reproduce and to roll out --------------
    run_id = args.run_id or f"{definition['name']}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir = args.out / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "run_id": run_id,
        "subset_name": definition["name"],
        "subset_path": str(subset_path),
        "episode_ids": episode_ids,
        "train_episode_ids": [int(e["episode_id"]) for e in train_eps],
        "val_episode_ids": [int(e["episode_id"]) for e in val_eps],
        "seed": args.seed,
        "source": str(args.source),
        "config": config,
        "obs_dim": int(train_obs.shape[1]),
        "action_dim": int(train_act.shape[1]),
        "final": history[-1] if history else {},
        "stay_put_baseline": baseline,
    }
    save_checkpoint(run_dir / "policy.pt", policy, metadata)
    (run_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (run_dir / "subset.json").write_text(json.dumps(definition, indent=2) + "\n")
    with open(run_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    if history and "val_position_l1_m" in history[-1]:
        ratio = history[-1]["val_position_l1_m"] / max(baseline["position_l1_m"], 1e-12)
        verdict = "beats" if ratio < 1 else "DOES NOT BEAT"
        print(f"\n  policy {verdict} stay-put: "
              f"{history[-1]['val_position_l1_m']*1000:.3f} vs "
              f"{baseline['position_l1_m']*1000:.3f} mm/step (ratio {ratio:.2f})")

    print(f"\nSaved run -> {run_dir}")
    print(f"  roll out with: python scripts/06_rollout_policy.py --run {run_dir}")


if __name__ == "__main__":
    main()
