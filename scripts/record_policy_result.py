"""Record one completed policy run in the subset experiment CSV.

Reads a Stage 05 run, its Stage 04 subset metrics, and (optionally) a Stage 07
evaluation. It fills the matching planned row or appends a row for a repeated
run. This is a lightweight bookkeeping step; it does not train or evaluate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd


DEFAULT_RUNS = Path("results/policies")
DEFAULT_RESULTS = Path("results/subset_experiment_results_template.csv")
DEFAULT_EVALUATIONS = Path("results/evaluations")
DEFAULT_CHARACTERIZATION = Path("results/characterization/subset_metrics")


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_characterization(subset_path: str, subset_name: str, root: Path) -> dict:
    subset_file = Path(subset_path)
    metrics_path = root / subset_file.parent.name / subset_file.name
    if not metrics_path.is_file():
        # Fall back to the coffee task directory for older relative paths.
        metrics_path = root / "coffee" / f"{subset_name}.json"
    return _read_json(metrics_path)


def _best_training_record(run_dir: Path, metadata: dict) -> dict:
    log_path = run_dir / "train_log.csv"
    if log_path.is_file():
        log = pd.read_csv(log_path)
        if "is_best" in log.columns:
            best = log[log["is_best"].astype(str).str.lower().isin(("true", "1"))]
            if not best.empty:
                return best.iloc[-1].to_dict()
        if not log.empty:
            return log.iloc[-1].to_dict()
    return metadata.get("best_checkpoint", {})


def record_run(run_dir: Path, results_path: Path, evaluations_dir: Path,
               characterization_dir: Path) -> None:
    metadata = _read_json(run_dir / "config.json")
    if not metadata:
        raise FileNotFoundError(f"Missing completed Stage 05 config: {run_dir / 'config.json'}")
    run_id = metadata.get("run_id", run_dir.name)
    subset_name = metadata.get("subset_name", "")
    subset_definition = _read_json(run_dir / "subset.json")
    if not subset_definition:
        subset_definition = _read_json(Path(metadata.get("subset_path", "")))
    if not subset_definition:
        raise FileNotFoundError(f"Could not load subset definition for {run_id}")

    best = _best_training_record(run_dir, metadata)
    config = metadata.get("config", {})
    characterization = _metric_characterization(
        metadata.get("subset_path", ""), subset_name, characterization_dir
    ).get("metrics", {})
    evaluation = _read_json(evaluations_dir / f"{run_id}.json")
    rollout = evaluation.get("aggregate", {})

    smoothness = characterization.get("temporal_smoothness", {}).get("mean", "")
    diversity = characterization.get("action_diversity", {}).get("value", "")
    redundancy = characterization.get("trajectory_redundancy", {}).get("value", "")
    best_position_m = best.get("val_position_l1_m")
    baseline_m = metadata.get("stay_put_baseline", {}).get("position_l1_m")
    row = {
        "run_id": run_id,
        "dataset_id": subset_name,
        "task_index": subset_definition.get("task_index", ""),
        "num_episodes": len(subset_definition.get("episode_ids", [])),
        "selection_method": subset_definition.get("selection_method", ""),
        "selection_seed": subset_definition.get("seed", ""),
        "model_seed": metadata.get("seed", ""),
        "train_episode_count": len(metadata.get("train_episode_ids", [])),
        "val_episode_count": len(metadata.get("val_episode_ids", [])),
        "mean_temporal_smoothness": smoothness,
        "mean_action_diversity": diversity,
        "trajectory_redundancy": redundancy,
        "model_type": config.get("model_type", "mlp"),
        "input_modalities": "main_rgb+wrist_rgb+eef_state" if config.get("model_type") == "vision" else "eef_state",
        "target_representation": "delta_pose_6d+gripper",
        "image_height": config.get("image_size", ["", ""])[0],
        "image_width": config.get("image_size", ["", ""])[1],
        "hidden_sizes": json.dumps(config.get("hidden_sizes", []), separators=(",", ":")),
        "dropout": config.get("dropout", ""),
        "epochs_configured": config.get("epochs", ""),
        "best_epoch": best.get("epoch", ""),
        "batch_size": config.get("batch_size", ""),
        "learning_rate": config.get("learning_rate", ""),
        "weight_decay": config.get("weight_decay", ""),
        "train_loss_at_best_epoch": best.get("train_loss", ""),
        "val_loss_at_best_epoch": best.get("val_loss", best.get("validation_loss", "")),
        "best_validation_position_l1_mm": best_position_m * 1000 if best_position_m is not None else "",
        "stay_put_position_l1_mm": baseline_m * 1000 if baseline_m is not None else "",
        "rollout_episode_count": rollout.get("episode_count", ""),
        "eef_deviation_mean_mm": rollout.get("eef_deviation_mean_mm_mean", ""),
        "eef_deviation_final_mm": rollout.get("eef_deviation_final_mm_mean", ""),
        "mean_ik_residual": rollout.get("policy_ik_residual_mean_mean", ""),
        "joint_limit_violation_rate": rollout.get("policy_limit_violation_rate_mean", ""),
        "policy_unstable": rollout.get("policy_unstable_rate", ""),
        "notes": "rollout pending" if not evaluation else "recorded from Stage 05/07 artifacts",
    }

    with results_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields:
        raise ValueError(f"Results CSV has no header: {results_path}")

    match = next((i for i, old in enumerate(rows) if old.get("run_id") == run_id), None)
    if match is None:
        match = next(
            (i for i, old in enumerate(rows)
             if old.get("dataset_id") == subset_name and not old.get("run_id")),
            None,
        )
    if match is None:
        rows.append({field: "" for field in fields})
        match = len(rows) - 1
    rows[match].update({key: value for key, value in row.items() if key in fields})

    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recorded {run_id} in {results_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--evaluations", type=Path, default=DEFAULT_EVALUATIONS)
    parser.add_argument("--characterization", type=Path, default=DEFAULT_CHARACTERIZATION)
    args = parser.parse_args()
    record_run(args.runs / args.run_id, args.results, args.evaluations, args.characterization)


if __name__ == "__main__":
    main()
