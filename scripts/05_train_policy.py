#!/usr/bin/env python3
"""Stage 05 -- train a baseline BC policy on one episode subset.

    python scripts/05_train_policy.py --describe-actions          # inspect first
    python scripts/05_train_policy.py --task 0 --episodes 50      # make + train
    python scripts/05_train_policy.py --subset data/subsets/coffee/xyz.json

Training always runs against a subset *definition file*. When you pass
--task/--episodes/--seed instead of --subset, one is created and saved first, so
there is never a trained policy whose episode list was not written down --
that is what lets stage 04 characterize exactly what stage 05 trained on.

The default policy maps two camera images plus a 7-D robot state to a 10-D
delta-pose target. Set ``model_type: mlp`` to reproduce the proprioception-only
baseline.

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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import hydra_loader as loader
from src.data.vision_dataset import HydraVisionDataset
from src.policies.mlp_bc import (
    MLPPolicy,
    frames_from_episodes,
    save_checkpoint,
    split_episodes,
    stay_put_baseline,
    train_bc,
)
from src.policies.vision_bc import (
    VisionBCPolicy,
    save_vision_checkpoint,
    train_vision_bc,
)

DEFAULTS = {
    "model_type": "vision",
    "hidden_sizes": [256, 256],
    "dropout": 0.0,
    "normalization": "none",
    "color_jitter": 0.0,
    "image_size": [96, 128],
    "epochs": 100,
    "patience": None,
    "min_delta": 0.0,
    "batch_size": 64,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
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
    parser.add_argument("--episodes", type=int, default=50, help="episodes in the subset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=None,
                        help="seed for the train/validation episode split (defaults to --seed)")
    parser.add_argument("--config", type=Path, default=Path("configs/policy/mlp_bc.yaml"))
    parser.add_argument("--epochs", type=int, default=None,
                        help="override the epoch limit in the config (useful for short screening runs)")
    parser.add_argument("--series-name", default="training",
                        help="label for an experiment series shown in the overall progress bar")
    parser.add_argument("--series-index", type=int, default=1,
                        help="1-based run number within the series")
    parser.add_argument("--series-total", type=int, default=1,
                        help="planned number of runs in the series")
    parser.add_argument("--out", type=Path, default=Path("results/policies"))
    parser.add_argument("--subset-dir", type=Path, default=Path("data/subsets"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--eval-episodes", type=Path, default=None,
                        help="JSON of episode ids used as a FIXED evaluation set shared "
                             "by every run. Without it each subset is scored on its own "
                             "held-out episodes -- different episodes per subset, which "
                             "confounds any comparison between them.")
    parser.add_argument("--describe-actions", action="store_true",
                        help="print action-space diagnostics and exit")
    args = parser.parse_args()
    split_seed = args.seed if args.split_seed is None else args.split_seed
    if args.series_total < 1 or not 1 <= args.series_index <= args.series_total:
        parser.error("require 1 <= --series-index <= --series-total")

    config = load_config(args.config if args.config and args.config.exists() else None)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be at least 1")
        config["epochs"] = args.epochs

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
    # Use the explicit episode IDs; subset task labels are human-readable and
    # may differ from HYDRA's canonical full instruction string.
    episodes = loader.load_episodes(frames, episode_ids)

    if args.eval_episodes:
        # Fixed evaluation set: every policy is scored on the SAME episodes, so a
        # difference in the reported loss or deviation is attributable to the
        # training subset rather than to which episodes that subset happened to
        # hold out. Selecting a subset for high action magnitude would otherwise
        # also hand it intrinsically harder evaluation episodes.
        payload = json.loads(args.eval_episodes.read_text())
        eval_ids = payload["episode_ids"] if isinstance(payload, dict) else payload
        overlap = sorted(set(eval_ids) & set(episode_ids))
        if overlap:
            raise SystemExit(
                f"{len(overlap)} evaluation episodes are also in the training subset "
                f"({overlap[:8]}...). The evaluation set must be disjoint from it."
            )
        train_eps = episodes
        val_eps = loader.load_episodes(frames, eval_ids)
        print(f"  fixed eval set: {len(train_eps)} train / {len(val_eps)} eval "
              f"(shared across runs)")
    else:
        train_eps, val_eps = split_episodes(episodes, config["val_fraction"], split_seed)
        print(f"  split by episode: {len(train_eps)} train / {len(val_eps)} val"
              f"   ! per-subset eval set -- pass --eval-episodes to make runs comparable")

    # Seed before constructing the model so initialization, as well as the
    # training-time randomness, is controlled by --seed.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if config["model_type"] == "vision":
        train_data = HydraVisionDataset(args.source, train_eps, image_size=config["image_size"])
        val_data = HydraVisionDataset(args.source, val_eps, image_size=config["image_size"]) if val_eps else None
        train_obs, train_act = train_data.observations, train_data.targets
        val_act = val_data.targets if val_data is not None else np.empty((0, 10), np.float32)
        policy = VisionBCPolicy(
            action_dim=train_act.shape[1], state_dim=train_obs.shape[1],
            hidden_sizes=tuple(config["hidden_sizes"]), dropout=config["dropout"],
            normalization=config["normalization"],
        )
        policy.fit_normalizer(train_obs, train_act)
        train_count = len(train_data)
        val_count = len(val_data) if val_data is not None else 0
        train_function = train_vision_bc
        train_args = (policy, train_data, val_data)
        print(f"  two-camera + state policy: {list(config['image_size'])} px, "
              f"state {train_obs.shape[1]} -> {config['hidden_sizes']} -> target {train_act.shape[1]}")
    elif config["model_type"] == "mlp":
        train_data = val_data = None
        train_obs, train_act = frames_from_episodes(train_eps)
        val_obs, val_act = (
            frames_from_episodes(val_eps) if val_eps else (np.empty((0, 0)), np.empty((0, 0)))
        )
        policy = MLPPolicy(
            obs_dim=train_obs.shape[1], action_dim=train_act.shape[1],
            hidden_sizes=tuple(config["hidden_sizes"]), dropout=config["dropout"],
        )
        policy.fit_normalizer(train_obs, train_act)
        train_count, val_count = len(train_obs), len(val_obs)
        train_function = train_bc
        train_args = (policy, train_obs, train_act, val_obs if len(val_obs) else None,
                      val_act if len(val_act) else None)
        print(f"  MLP policy: obs {train_obs.shape[1]} -> {config['hidden_sizes']} -> target {train_act.shape[1]}")
    else:
        raise ValueError("model_type must be 'vision' or 'mlp'")
    print(f"  {train_count} train frames, {val_count} val frames | loss={config['loss']}")

    # A policy that cannot beat "stand still" has learned nothing, which the
    # loss curve alone will not tell you.
    baseline = stay_put_baseline(val_act if len(val_act) else train_act)
    print(f"  stay-put baseline: position L1 = {baseline['position_l1_m']*1000:.3f} mm/step")

    history = train_function(
        *train_args,
        epochs=config["epochs"], batch_size=config["batch_size"],
        learning_rate=config["learning_rate"], weight_decay=config["weight_decay"],
        loss_kind=config["loss"], seed=args.seed, device=args.device,
        log_every=max(1, config["epochs"] // 10),
        **({"patience": config["patience"], "min_delta": config["min_delta"]}
           if config["model_type"] == "vision" else {}),
        **({"color_jitter": config["color_jitter"]}
           if config["model_type"] == "vision" else {}),
        **({"series_name": args.series_name, "series_index": args.series_index,
            "series_total": args.series_total} if config["model_type"] == "vision" else {}),
    )
    best_record = next((record for record in history if record.get("is_best")),
                       history[-1] if history else {})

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
        "fixed_eval_set": bool(args.eval_episodes),
        "seed": args.seed,
        "split_seed": split_seed,
        "source": str(args.source),
        "config": config,
        "obs_dim": int(train_obs.shape[1]),
        "action_dim": int(train_act.shape[1]),
        "final": history[-1] if history else {},
        "best_checkpoint": {
            "epoch": best_record.get("epoch"),
            "validation_loss": best_record.get("val_loss"),
            "validation_position_l1_m": best_record.get("val_position_l1_m"),
        },
        "stay_put_baseline": baseline,
    }
    if config["model_type"] == "vision":
        save_vision_checkpoint(run_dir / "policy.pt", policy, metadata)
        train_data.close()
        if val_data is not None:
            val_data.close()
    else:
        save_checkpoint(run_dir / "policy.pt", policy, metadata)
    (run_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (run_dir / "subset.json").write_text(json.dumps(definition, indent=2) + "\n")
    with open(run_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    if best_record and "val_position_l1_m" in best_record:
        ratio = best_record["val_position_l1_m"] / max(baseline["position_l1_m"], 1e-12)
        verdict = "beats" if ratio < 1 else "DOES NOT BEAT"
        print(f"\n  best checkpoint: epoch {best_record['epoch']} "
              f"(val loss {best_record['val_loss']:.6f})")
        print(f"  policy {verdict} stay-put: "
              f"{best_record['val_position_l1_m']*1000:.3f} vs "
              f"{baseline['position_l1_m']*1000:.3f} mm/step (ratio {ratio:.2f})")

    print(f"\nSaved run -> {run_dir}")
    print(f"  roll out with: python scripts/06_rollout_policy.py --run {run_dir}")


if __name__ == "__main__":
    main()
