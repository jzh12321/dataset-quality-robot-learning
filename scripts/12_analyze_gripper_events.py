"""Summarize saved rollout tracking at demonstration gripper transitions.

This is a lightweight proxy analysis, not a task-success metric. It compares
policy tracking at expert open/close transition frames in teacher-forced runs.
It does not measure whether the policy itself grasps or releases an object.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


DEFAULT_ROLLOUTS = Path("results/rollouts")
DEFAULT_OUTPUT = Path("results/evaluations/gripper_event_metrics.csv")


def summarize_run(run_dir: Path) -> dict:
    all_error: list[float] = []
    close_error: list[float] = []
    open_error: list[float] = []
    event_command_match: list[bool] = []
    event_count = 0
    episodes = 0

    for path in sorted(run_dir.glob("rollout_ep*.npz")):
        with np.load(path) as data:
            required = {"demo_actions", "demo_tcp_position", "policy_tcp_position", "policy_predictions"}
            if not required.issubset(data.files):
                continue
            commands = np.asarray(data["demo_actions"][:, 6])
            transitions = np.flatnonzero(np.diff(commands) != 0) + 1
            if transitions.size == 0:
                continue

            error_mm = np.linalg.norm(
                data["policy_tcp_position"] - data["demo_tcp_position"], axis=1
            ) * 1000.0
            predicted_gripper = np.asarray(data["policy_predictions"][:, 9]) > 0.5
            expert_open = commands[transitions] > 0.5
            matches = predicted_gripper[transitions] == expert_open

            for index, is_open, matches_expert in zip(transitions, expert_open, matches):
                error = float(error_mm[index])
                all_error.append(error)
                (open_error if is_open else close_error).append(error)
                event_command_match.append(bool(matches_expert))
            event_count += int(transitions.size)
            episodes += 1

    def avg(values: list[float]) -> float | str:
        return float(np.mean(values)) if values else ""

    return {
        "run_id": run_dir.name,
        "episodes_with_events": episodes,
        "gripper_transition_count": event_count,
        "close_transition_count": len(close_error),
        "open_transition_count": len(open_error),
        "eef_error_at_any_transition_mean_mm": avg(all_error),
        "eef_error_at_close_mean_mm": avg(close_error),
        "eef_error_at_open_mean_mm": avg(open_error),
        "predicted_gripper_matches_expert_at_transition_rate": avg(
            [float(value) for value in event_command_match]
        ),
        "interpretation": "teacher-forced event-frame proxy; not object grasp/release success",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="analyze one run; default analyzes all saved runs")
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    run_dirs = (
        [args.rollouts / args.run_id]
        if args.run_id
        else sorted(path.parent for path in args.rollouts.glob("*/rollout_ep*.npz"))
    )
    # Deduplicate directories when multiple episode files exist.
    run_dirs = list(dict.fromkeys(run_dirs))
    rows = [summarize_run(path) for path in run_dirs if path.is_dir()]
    if not rows:
        raise SystemExit(f"No saved rollout episodes found under {args.rollouts}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote gripper-event proxy metrics for {len(rows)} runs -> {args.out}")
    print("These metrics use expert transition frames and do not establish grasp success.")


if __name__ == "__main__":
    main()
