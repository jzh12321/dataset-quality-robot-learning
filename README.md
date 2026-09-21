# Veritas — dataset quality vs. downstream robot-policy performance

Can properties of a robot manipulation training dataset predict how well a
policy trained on it will perform — without training the policy first?

We measure candidate dataset characteristics (temporal smoothness, action
diversity, trajectory redundancy, …) over many training subsets of the Stanford
HYDRA dataset, train a policy on each subset, evaluate the resulting rollouts,
and then fit a scorer `f(dataset features) → policy performance`.

## Pipeline

Each stage reads the previous stage's output off disk and writes its own, so any
stage can be re-run without repeating the expensive ones.

| # | Script | Does | Writes |
|---|--------|------|--------|
| 01 | `scripts/01_prepare_dataset.py` | Validate raw episodes | `data/processed/{episodes,tasks,excluded_episodes}.csv` |
| 02 | `scripts/02_characterize_data.py` | Metrics over tasks / episode collections | `results/characterization/{episode,task}_metrics/` |
| 03 | `scripts/03_generate_subsets.py` | Build experimental subsets | `data/subsets/<task>/<subset_id>.json` |
| 04 | `scripts/04_characterize_subsets.py` | Same metrics, per subset → features **X** | `results/characterization/subset_metrics/` |
| 05 | `scripts/05_train_policy.py` | Train a policy on one subset | `results/policies/<run_id>/` |
| 06 | `scripts/06_rollout_policy.py` | Run the policy in the eval env | `results/rollouts/<run_id>/` |
| 07 | `scripts/07_evaluate_rollouts.py` | Score rollouts → performance **y** | `results/evaluations/<run_id>.json` |
| 08 | `scripts/08_build_scorer_dataset.py` | Join **X** with **y**, one row per subset | `results/scorer/scorer_dataset.csv` |
| 09 | `scripts/09_train_scorer.py` | Fit the dataset-quality scorer | `results/scorer/<run_id>/` |
| 10 | `scripts/10_evaluate_scorer.py` | Held-out scorer evaluation | `results/scorer/<run_id>/evaluation.json` |
| 11 | `scripts/11_analyze_experiments.py` | Ablations, correlations, paper figures | `results/figures/` |

The join at stage 08 is the point of the whole project:

```
subset D_i  →  dataset features X_i  →  observed policy performance y_i
```

## Status

Stages 01–02 are the current work. Stages 03–11 exist as documented stubs that
raise `NotImplementedError`; nothing downstream is implemented yet.

Already working:

- `notebooks/EDA.py` — exploratory analysis of HYDRA in LeRobot v3.0 format
  (shard discovery, schema, distributions, per-episode metrics, video/trajectory
  visualization). A `# %%` cell script: open it in VS Code's Jupyter interactive
  window and run cell by cell.
- `src/metrics/` — temporal smoothness, action diversity, trajectory redundancy.
- `src/data/subset.py` — `HydraSubset`: episode selection, lazy loading, and
  subset definition files. See its docstring for two known follow-ups.

## Layout

```
configs/        dataset / policy / scorer / experiment configuration
data/raw/       original HYDRA data — read-only, never committed
data/processed/ episode index produced by stage 01
data/subsets/   subset definitions (episode IDs only, no copied data)
src/            reusable code: data, metrics, policies, rollout, scorer
scripts/        one numbered entry point per pipeline stage
results/        characterization, policies, rollouts, evaluations, scorer, figures
notebooks/      exploratory analysis
tests/          metric smoke tests
```

## Design rules

1. **Raw data is read-only and untracked.** Episodes are excluded by recording
   them in `excluded_episodes.csv`, never by editing `data/raw/`.
2. **Subsets are episode-ID lists, not copies.** A subset is a JSON definition:
   episode IDs, selection method, task, seed, metadata.
3. **One subset definition, two consumers.** Characterization and policy
   training read the same file, so a characterized subset and a trained subset
   are provably the same episodes.
4. **Raw metadata and derived metrics stay apart.** `data/processed/` holds
   facts about episodes; `results/characterization/` holds things we computed.
5. **Training, rollout, and evaluation are three stages.** Rollouts are saved
   raw so evaluation metrics can change without re-running any policy.
6. **Metrics live in `src/metrics/`,** never in a notebook — the notebook
   imports them.
7. **Every experiment is reproducible** from its subset definition, config,
   seed, and checkpoint. All four are saved next to each run.

## Setup

```bash
pip install -r requirements.txt
```

Then download the raw dataset — see [data/raw/README.md](data/raw/README.md).

Run scripts and tests from the repository root, so that `src` is importable:

```bash
python scripts/01_prepare_dataset.py
pytest
```
