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

Stages 01–02 are the current work. Stages 05–06 now have a working baseline
(BC + MuJoCo rollout). Stages 03–04 and 07–11 are documented stubs that raise
`NotImplementedError`.

Already working:

- `notebooks/EDA.py` — exploratory analysis of HYDRA in LeRobot v3.0 format
  (shard discovery, schema, distributions, per-episode metrics, video/trajectory
  visualization). A `# %%` cell script: open it in VS Code's Jupyter interactive
  window and run cell by cell.
- `src/metrics/` — temporal smoothness, action diversity, trajectory redundancy.
- `src/data/hydra_schema.py` — **what HYDRA's arrays actually mean**, recovered
  from the data. Read this first; the layout is not what the metadata claims.
- `src/data/hydra_loader.py` — multi-shard raw loading and the episode index.
- `scripts/transfer_check.py` — verifies real episodes transfer onto the MuJoCo
  Franka (reach, Euler convention, IK feasibility, action-vs-achieved drift).
- `src/data/subset.py` — `HydraSubset`: episode selection, lazy loading, and
  subset definition files. See its docstring for two known follow-ups.
- `src/policies/mlp_bc.py` + `scripts/05_train_policy.py` — baseline behavior
  cloning: MLP over one 8-D state → 7-D EEF action, MSE or L1, episode-level
  train/val split, checkpoints that carry their own normalization.
- `src/rollout/mujoco_franka.py` + `scripts/06_rollout_policy.py` — MuJoCo
  Franka Panda executing 7-D EEF actions through damped-least-squares IK.

### Baseline quickstart

```bash
python scripts/transfer_check.py --episode 0                # validate assumptions
python scripts/05_train_policy.py --task 0 --episodes 30 --seed 0
python scripts/06_rollout_policy.py --run results/policies/<run_id> --mode closed_loop
```

## How to read the HYDRA data

LeRobot names every dimension `motor_N`, which says nothing. The real layout,
recovered from `meta/stats.json` plus the parquet:

| field | dims | meaning |
|---|---|---|
| `observation.state` | 0:3 | EEF position, metres, base frame |
| | 3:6 | EEF orientation, **Euler XYZ extrinsic**, radians |
| | 6 | **dead** — exactly 0.0 in all 358 234 frames |
| | 7 | gripper width, metres, 0–0.08 |
| `action` | 0:3 | **commanded** position delta, m, clipped ±0.025 |
| | 3:6 | **commanded** orientation delta, rad, clipped ±0.25 |
| | 6 | gripper, **binary** {0 = close, 1 = open} |
| `next.reward` | — | end-of-episode marker (1 on the last frame of all 570), **not** success |

Two traps:

1. **Actions are commands, not outcomes.** Best-fit `achieved = k · commanded`
   gives k = 0.40 / 0.59 / 0.50 per axis; integrating actions drifts 0.389 m
   over one episode. Anything needing real motion uses state differences.
2. **Never difference or regress raw Euler angles.** Roll is bimodal at −π
   (194 008 frames) and +π (86 880) — the same rotation — with ~54 frames
   between. Their mean is 0, the opposite rotation.

There are **no object poses** in this dataset. The only exteroception is two
240×320 videos (`observation.images.image`, `observation.images.wrist_image`).

### The baseline is blind, and that is measurable

`mlp_bc` sees proprioception only, so it cannot know where the mug or the
toaster is and can at best reproduce an average trajectory. On 30 real coffee
episodes it beats a do-nothing "stay put" policy by only **31 %**
(2.30 vs 3.36 mm/step), and rollout EEF deviation is **236–319 mm**. That is the
ceiling of a blind policy, not a bug — `scripts/05_train_policy.py` prints the
stay-put comparison every run so this stays visible.

Solving these tasks needs the cameras. The practical route is not to hand-roll a
vision encoder but to train LeRobot's own policies (ACT, Diffusion Policy) which
consume this dataset format and both camera streams directly.

### What the rollout does and does not measure

HYDRA is real-robot Franka data — the released `stanford_hydra_dataset` is the
real-world half of the paper (making coffee, sorting dishes, making toast), and
no simulator reproduces those tasks. So there is **no task success rate to
collect**, and the harness measures something else: whether the policy's
commanded EEF trajectory is executable and demo-like.

`y_i` therefore comes from `{eef_deviation, ik_residual, joint_limit_violations}`
rather than from success. Verified properties: the harness is deterministic
(identical actions → exactly 0 deviation), sensitive (a 2 % action perturbation →
26 mm deviation), and discriminating (`ik_residual` 0.0 for reachable commands
vs 1.7 for unreachable ones).

The reference trajectory is the demo's **absolute** EEF poses replayed through
the same IK — median error 0.000 mm, `ik_residual` ~1e-7 — not its integrated
actions, which would drift 0.389 m.

Both rollout modes work. `--mode closed_loop` feeds the policy observations
rebuilt from the simulator, so errors compound as they would on hardware; it is
possible because every field HYDRA records is proprioceptive.

If you need true task success rates, the honest route is a sim-native dataset —
**RoboCasa** is the closest match (MuJoCo kitchens, 100 tasks including
button-press and insertion, 100 K trajectories, built-in success conditions) —
keeping HYDRA as the real-data characterization case study.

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
