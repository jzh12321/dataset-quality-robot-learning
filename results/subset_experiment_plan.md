# Behavior-cloning subset experiment plan

## Fixed settings

Start with task 0 (coffee) and 50 episodes per subset. Use the same episode-level
train/validation split rule, policy architecture, input/output representation,
optimizer settings, and fast config for every run. The fast config uses 64x80
images, batch size 128, a 30-epoch ceiling, and early stopping after 5 epochs
without validation improvement. Keep model seed fixed for the first comparison;
repeat promising cells with additional seeds later.

The smoothness code reports mean distance between consecutive action vectors,
so **lower `temporal_smoothness` means smoother demonstrations**. Higher
`action_diversity` means greater action variance. Stage 04 should calculate the
actual metrics for every selected subset before training; these measured values
are the analysis inputs, not just the intended labels below.

## Planned subsets

| Dataset ID | Smoothness goal | Diversity goal | Selection | Episodes |
|---|---|---|---|---:|
| coffee_smooth_diverse_n50 | Smooth (low metric) | High | Rank episodes toward the smooth/high-diversity corner | 50 |
| coffee_smooth_lowdiv_n50 | Smooth (low metric) | Low | Rank episodes toward the smooth/low-diversity corner | 50 |
| coffee_rough_diverse_n50 | Rough (high metric) | High | Rank episodes toward the rough/high-diversity corner | 50 |
| coffee_rough_lowdiv_n50 | Rough (high metric) | Low | Rank episodes toward the rough/low-diversity corner | 50 |
| coffee_random_seed0_n50 | Unfiltered | Unfiltered | Random sample, seed 0 | 50 |
| coffee_random_seed1_n50 | Unfiltered | Unfiltered | Random sample, seed 1 | 50 |

For each corner, rank smoothness and diversity within task 0, scale each rank to
[0, 1], and choose the 50 episodes closest to the requested corner. Subsets may
overlap. Record their actual mean smoothness, mean diversity, and redundancy in
Stage 04 so we can see whether each selection produced the intended contrast.

Pre-run audit: the four metric-corner subsets have 0-1 episodes in common
pairwise, so they test distinct parts of the task-0 data. The random controls
overlap the corners by 5-15 episodes and each other by 7 episodes. Even with
these mostly distinct data samples, six policy results are too few to train or
validate a reliable scorer.

## Run order

1. Run one subset with the fast config to confirm its training curve and runtime.
2. Record its losses with Stage 11, then evaluate it with Stage 06 teacher-
   forced rollout and summarize those results with Stage 07. Run Stage 11 again
   to add the rollout metrics to the same results row.
3. If the trial is useful, repeat the same config and sequence for the other
   subsets. Stage 11 fills the CSV from saved artifacts, avoiding manual
   transcription.
4. Build the Stage 08 scorer dataset only after multiple subset runs have
   results.

Stage 05 creates and records a subset definition automatically for random runs.
The four targeted corner subset JSONs and two random-control definitions are
ready under `data/subsets/coffee/`; all six have Stage 04 metrics recorded.

For the first run, use:

```powershell
python scripts/05_train_policy.py --subset data/subsets/coffee/coffee_smooth_diverse_n50.json --config configs/policy/vision_subset_fast.yaml --run-id coffee_smooth_diverse_fast
```

When it finishes, run teacher-forced rollout and summarize the result:

```powershell
python scripts/06_rollout_policy.py --run results/policies/coffee_smooth_diverse_fast --episodes 5 --model-path C:\Users\jzh12\.cache\robot_descriptions\mujoco_menagerie\franka_emika_panda\panda.xml
python scripts/07_evaluate_rollouts.py --run-id coffee_smooth_diverse_fast
python scripts/record_policy_result.py --run-id coffee_smooth_diverse_fast
```

After recording the completed policy losses in the CSV, build scorer rows with:

```powershell
python scripts/08_build_scorer_dataset.py
```

The six planned subset rows are enough to verify the scorer data path, but not
to train a reliable scorer. We need more independent subsets/tasks and repeated
policy seeds before interpreting scorer predictions.

## Current stopping point (no more runs required right now)

Two compatible 50-episode vision runs are complete: `coffee_smooth_diverse_fast`
and `coffee_smooth_lowdiv_fast`. Their side-by-side descriptive summary is in
`results/subset_experiment_analysis.md`; rerun `python
scripts/11_analyze_experiments.py` after recording new results to refresh it.
The summary shows validation loss of 0.711 versus 0.583, respectively, while
the corresponding mean teacher-forced EEF deviations are 265 mm and 295 mm.
This is only one seed and one pair of smooth subsets, so it does not support a
general conclusion about diversity. The large rollout deviations also mean
low per-step validation loss should not be presented as successful task
execution.

The scorer should remain untrained: two compatible rows cannot support a
held-out scorer evaluation. Older numeric-state MLP pilots (30/100 episodes)
and 5-episode smoke runs are deliberately excluded from the vision comparison
because their model inputs and training setups differ.

When resuming, the highest-value next steps are:

1. Define a closed-loop task completion metric and provide camera observations
   to the rollout environment; teacher-forced pose drift alone is not a task
   success measure.
2. If subset effects remain a research question, run the two rough corners and
   random controls with the same vision config, then repeat promising cells
   with additional model seeds.
3. Build/train/evaluate a scorer only after collecting enough independent
   dataset/task/seed results for a meaningful held-out split.

No training or rollout is needed to use the two saved models and current
analysis.

## First run outcome (historical)

`coffee_smooth_diverse_fast` completed all 30 epochs (early stopping did not
trigger). Its best checkpoint was epoch 29: train loss 0.5715, validation loss
0.7108, and validation position L1 2.20 mm versus 3.02 mm for the stay-put
baseline. Five teacher-forced validation rollouts had mean EEF deviation 265.00
mm, with no joint-limit violations or unstable episodes. This tracking deviation
is large despite the per-step validation improvement, so the policy is not yet
demonstrated to perform the task successfully. Stage 08 currently has one row;
it verifies the data path but cannot support scorer training.

The run took about 37 minutes on CPU. The current machine reports no CUDA device,
so repeating the same 30-epoch policy training for all five remaining subsets
would require several more hours. Treat those runs as the next experiment phase,
not as work that can be completed from the current checkpoint.
