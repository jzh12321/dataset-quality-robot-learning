# Subset experiment analysis

Source: `results/subset_experiment_results_template.csv`.
Only completed rows are included. All comparisons below are descriptive;
they are not statistically powered and do not establish causation.

Completed recorded policy runs: **6**.
Completed vision runs with 50 episodes: **6**.

## Completed 50-episode vision runs

| Run | Smoothness (lower=smoother) | Diversity | Train loss | Val loss | Val position L1 (mm) | Stay-put (mm) | Rollout mean EEF deviation (mm) | Final deviation (mm) | Limit violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| coffee_random_n50_seed0_fast | 0.03776 | 0.03494 | 0.573 | 0.595 | 2.32 | 3.21 | 296.0 | 346.7 | 0.048 |
| coffee_random_n50_seed1_fast | 0.03693 | 0.03473 | 0.560 | 0.651 | 2.29 | 3.13 | 250.2 | 288.5 | 0.000 |
| coffee_rough_diverse_fast | 0.04194 | 0.03597 | 0.551 | 0.726 | 2.44 | 3.76 | 245.8 | 288.0 | 0.000 |
| coffee_rough_lowdiv_fast | 0.03951 | 0.03398 | 0.586 | 0.691 | 2.47 | 3.49 | 321.4 | 415.0 | 0.020 |
| coffee_smooth_diverse_fast | 0.03371 | 0.03557 | 0.572 | 0.711 | 2.20 | 3.02 | 265.0 | 311.7 | 0.000 |
| coffee_smooth_lowdiv_fast | 0.03211 | 0.03333 | 0.584 | 0.583 | 2.15 | 2.99 | 294.7 | 406.6 | 0.018 |

## Preliminary interpretation

The smooth/low-diversity subset had validation loss lower by 0.128 than the smooth/diverse subset.
This is one comparison with a single model seed. The subsets have similar measured smoothness but differ only modestly in diversity, so it is a pilot observation rather than evidence that lower diversity generally improves behavior cloning.
Across these runs, mean teacher-forced EEF deviation was 278.9 mm. This metric measures tracking drift against recorded poses; it does not measure task completion.

## Scope and remaining work

- The 6 completed vision runs use the same architecture/settings and a 40/10 split rule. Their configured seed was 0, but older code seeded after model construction, so initial weights were not reliably matched.
- Completed planned subsets: 6 of 6. Remaining: none.
- The 100-episode numeric MLP pilot and 30-episode pilots use different inputs, model settings, and training budgets; do not combine them with the vision comparison.
- The scorer dataset has 6 compatible vision rows. This is too small for meaningful scorer training or held-out evaluation.
- The teacher-forced rollouts show substantial cumulative drift. A valid task-success evaluation needs a visually observed closed-loop environment and a task completion metric.
- This report is generated from saved artifacts; it does not start training or rollout jobs.
