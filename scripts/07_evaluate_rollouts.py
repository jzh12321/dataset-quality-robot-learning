"""Stage 07 -- aggregate saved rollout metrics into a compact evaluation.

Reads ``results/rollouts/<run_id>/rollout_metadata.json`` and writes
``results/evaluations/<run_id>.json``. The current rollout harness performs
teacher-forced EEF tracking, so these are tracking/safety metrics, not task
completion or real-robot success rates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median


DEFAULT_ROLLOUTS = Path("results/rollouts")
DEFAULT_OUTPUT = Path("results/evaluations")
METRIC_KEYS = (
    "eef_deviation_mean_m",
    "eef_deviation_final_m",
    "eef_deviation_max_m",
    "demo_replay_ik_residual",
    "policy_ik_residual_mean",
    "policy_limit_violation_rate",
)


def _summarize(run_dir: Path) -> dict:
    metadata_path = run_dir / "rollout_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing rollout metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    episodes = metadata.get("episodes", [])
    if not episodes:
        raise ValueError(f"No episode metrics recorded in {metadata_path}")

    aggregate = {}
    for key in METRIC_KEYS:
        values = [float(ep[key]) for ep in episodes if ep.get(key) is not None]
        if values:
            aggregate[f"{key}_mean"] = mean(values)
            aggregate[f"{key}_median"] = median(values)
            aggregate[f"{key}_max"] = max(values)
    unstable = [bool(ep.get("policy_unstable", False)) for ep in episodes]
    aggregate["policy_unstable_rate"] = sum(unstable) / len(unstable)
    aggregate["episodes_with_joint_limit_violation"] = sum(
        float(ep.get("policy_limit_violation_rate", 0.0)) > 0.0 for ep in episodes
    )
    aggregate["episode_count"] = len(episodes)

    # Provide millimeter copies for the EEF position deviations for readability.
    for key in (
        "eef_deviation_mean_m_mean",
        "eef_deviation_final_m_mean",
        "eef_deviation_max_m_mean",
    ):
        if key in aggregate:
            aggregate[key.replace("_m_mean", "_mm_mean")] = aggregate[key] * 1000.0

    return {
        "run_id": metadata.get("run_id", run_dir.name),
        "subset_name": metadata.get("subset_name"),
        "mode": metadata.get("mode"),
        "rolled_out_at": metadata.get("rolled_out_at"),
        "gravity_compensation": metadata.get("gravity_compensation"),
        "episode_metrics": episodes,
        "aggregate": aggregate,
        "interpretation": (
            "EEF deviation measures teacher-forced tracking against recorded poses. "
            "It is not a task-completion or real-robot success rate."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="evaluate one rollout run; default evaluates all")
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    run_dirs = (
        [args.rollouts / args.run_id]
        if args.run_id
        else sorted(path.parent for path in args.rollouts.glob("*/rollout_metadata.json"))
    )
    if not run_dirs:
        raise SystemExit(f"No rollout metadata found under {args.rollouts}")

    args.out.mkdir(parents=True, exist_ok=True)
    for run_dir in run_dirs:
        result = _summarize(run_dir)
        output_path = args.out / f"{result['run_id']}.json"
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        metrics = result["aggregate"]
        print(
            f"{result['run_id']}: {metrics['episode_count']} episodes | "
            f"mean EEF deviation "
            f"{metrics.get('eef_deviation_mean_mm_mean', float('nan')):.2f} mm | "
            f"unstable {metrics['policy_unstable_rate']:.1%} -> {output_path}"
        )


if __name__ == "__main__":
    main()
