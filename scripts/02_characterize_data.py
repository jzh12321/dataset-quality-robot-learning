"""Stage 02 -- run the characterization metrics over a collection of episodes.

Reads   : data/processed/episodes.csv, plus raw episodes on demand
Writes  : results/characterization/episode_metrics/
          results/characterization/task_metrics/

Takes any collection of episodes -- a whole task, or an arbitrary episode-ID
list -- and computes the metrics in src/metrics/ over it. Per-episode values and
the collection-level aggregate are both saved; the scorer later consumes the
aggregates.

The same entry point is reused by stage 04 for generated subsets, which is why
it must not assume its input is a full task.

Uses: src.metrics (temporal_smoothness, action_diversity, trajectory_redundancy)
"""


def main() -> None:
    raise NotImplementedError(
        "Stage 02 not implemented yet. Metric implementations are ready in "
        "src/metrics/; notebooks/EDA.py shows the per-episode loop."
    )


if __name__ == "__main__":
    main()
