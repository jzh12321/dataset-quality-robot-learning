# Model improvement follow-up

## Current six-run pilot

The six policies in `results/subset_experiment_results_template.csv` all use
the same baseline: two camera encoders plus state input, 64 x 80 images,
hidden sizes [256, 128], dropout 0.1, AdamW weight decay 0.0001, and a 30 epoch
ceiling with patience 5. The configs recorded model seed 0, but the old script
set the torch seed after model construction, so initial weights were not
reliably controlled. Seed timing is fixed for new runs; treat the six old
subset results as a pilot, not as strictly seed-matched comparisons.

Training loss decreased in all runs. Validation loss was higher than training
loss in five of six runs, so a generalization gap remains. The best validation
checkpoint was 0.002 to 0.007 below the final epoch in four runs and equal in
two. Best-checkpoint restoration helps avoid retaining a slightly worse final
epoch in those four runs. It does not establish that dropout or weight decay
caused better generalization; those settings were never ablated.

Joint-limit violation rates across the six teacher-forced simulator rollouts
were 0%, 1.8%, 0%, 2.0%, 4.8%, and 0%. No run was marked unstable. Violations
occurred in three runs, but six runs are not enough to infer a relationship to
subset type or validation loss. Inspect violating timesteps and keep this as a
safety metric; do not treat the current rollouts as real-robot safety evidence.

## New diagnostics and options

- `scripts/12_analyze_gripper_events.py` reads saved rollout NPZ files and
  writes `results/evaluations/gripper_event_metrics.csv`. Across the six main
  runs, mean EEF error at expert gripper transitions is about 283 mm. The
  policy's thresholded gripper prediction matches the expert command at those
  exact frames about 31% of the time. This flags a possible gripper prediction
  problem, but it is a teacher-forced frame-level proxy, not a grasp/release
  success measure. Exact-frame matching is strict and can penalize a command
  that is early or late by even one timestep.
- Vision BC now supports optional `normalization: layernorm` or
  `normalization: batchnorm`, defaulting to `none` so old runs/checkpoints retain
  their behavior. It also supports optional training-only shared
  brightness/contrast jitter (`color_jitter`, default 0); validation images
  are never augmented.
- `configs/policy/vision_subset_96x128.yaml` changes only image resolution from
  the baseline. It has not been trained, so image detail at 64 x 80 is still an
  open question.
- The training checkpoint is at `results/policies/<run_id>/policy.pt`.
  `config.json` records its settings, `train_log.csv` stores epoch curves, and
  `subset.json` records the selected episodes.

## Short screening protocol

First screen candidates on the same 50 episodes, split, model seed (0), and
10-epoch cap. Stage 05 now accepts `--epochs` to override the config and seeds
before creating the model. A 10-epoch run is faster, but it is only an early screening signal: a candidate may
need longer to reach its best validation loss. Each run saves a checkpoint and
loss curve under its run ID. Keep these rows in the separate
`results/model_screening_results.csv`, not the completed subset experiment
table.

```powershell
python scripts/05_train_policy.py --subset data/subsets/coffee/coffee_random_n50_seed0.json --config configs/policy/vision_subset_fast.yaml --epochs 10 --seed 0 --run-id screen10_baseline_seed0
python scripts/14_record_screening_result.py --run-id screen10_baseline_seed0 --method baseline

python scripts/05_train_policy.py --subset data/subsets/coffee/coffee_random_n50_seed0.json --config configs/policy/vision_ablate_smaller_head.yaml --epochs 10 --seed 0 --run-id screen10_smaller_head_seed0
python scripts/14_record_screening_result.py --run-id screen10_smaller_head_seed0 --method smaller_head
```

This first pair tests whether a smaller head helps at the same short budget.
If continuing, use the same command pattern and `--epochs 10 --seed 0` for
`vision_ablate_color_jitter.yaml`, `vision_ablate_layernorm.yaml`,
`vision_ablate_batchnorm.yaml`, `vision_ablate_no_dropout.yaml`,
`vision_ablate_no_weight_decay.yaml`, and `vision_subset_96x128.yaml`. Run them
one at a time. Don’t compare a 10-epoch result directly with the old 30-epoch
results as if the budgets were equal.

### Screening and full-run status

All eight short screening methods have completed. LayerNorm and BatchNorm,
plus the baseline, were then trained with a 30-epoch cap and early stopping.
Their results are recorded in `results/model_screening_results.csv`.

| Full run | Epochs completed | Best epoch | Best validation loss | Position L1 (mm) | Final validation loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 30 | 27 | 0.5961 | 2.327 | 0.5969 |
| LayerNorm | 22 | 17 | **0.5737** | **2.245** | 0.5796 |
| BatchNorm | 11 | 6 | 0.6060 | 2.302 | 0.6230 |

LayerNorm is the current candidate to carry forward: it has the best validation
loss and position L1 among these full runs. Its validation loss increased
slightly after epoch 17, and its train/validation gap is larger than the
baseline's, so confirm it with another seed before treating the gain as
reliable. BatchNorm stopped early and performed worse than baseline on
validation loss. These are validation results, not independent test-set or
task-success evaluation.

### LayerNorm seed repeat

The seed 1 and seed 2 runs used the same 50-episode subset definition, but
Stage 05 also used `--seed` to choose the train/validation split. Their
validation and rollout episodes therefore differ from seed 0. The recorded
validation losses (0.5737, 0.7078, 0.6973) and five-episode rollouts cannot be
used as a clean model-seed comparison. Stage 05 now accepts `--split-seed` so
future repeats can keep the split fixed while changing model initialization.
Repeat model seeds 1 and 2 with `--split-seed 0` before drawing a conclusion.

Those fixed-split repeats are now complete. All three models were trained on
the same train/validation episodes and rolled out on the same five validation
episodes (280, 300, 378, 97, 38):

| Model seed | Best validation loss | Position L1 (mm) | Mean rollout EEF deviation (mm) | Mean final deviation (mm) | Episodes with limit violations |
|---:|---:|---:|---:|---:|---:|
| 0 | **0.5737** | 2.245 | 293.7 | 342.0 | 1/5 |
| 1 | 0.5789 | **2.230** | 297.1 | 415.4 | 1/5 |
| 2 | 0.5794 | 2.265 | 265.8 | 276.5 | 0/5 |

Validation loss and position L1 are consistent across these three fixed-split
seeds, supporting LayerNorm as a stable validation improvement over the
baseline (0.5961 validation loss; 2.327 mm position L1). Rollout metrics vary
more, especially final deviation, so rollout tracking needs a broader check.

All 10 held-out episodes have now been evaluated for each LayerNorm seed:

| Model seed | Mean EEF deviation (mm) | Mean final deviation (mm) | Mean max deviation (mm) | Episodes with limit violations | Unstable episodes |
|---:|---:|---:|---:|---:|---:|
| 0 | 282.4 | 337.4 | 374.8 | 1/10 | 0/10 |
| 1 | 287.7 | 357.5 | 487.4 | 2/10 | 0/10 |
| 2 | 238.1 | 233.6 | 328.8 | 0/10 | 0/10 |

To compare rollout performance against baseline fairly, evaluate the baseline
checkpoint on these same 10 held-out episodes. No additional training is
needed for that comparison.

The baseline seed 1 and 2 runs and rollouts are now complete. All six models
were evaluated on the same 10 held-out episodes:

| Model | Seed | Best validation loss | Position L1 (mm) | Mean EEF deviation (mm) | Mean final deviation (mm) | Limit-violation episodes |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 0.5961 | 2.327 | 296.5 | 400.8 | 1/10 |
| Baseline | 1 | 0.5935 | 2.309 | 275.7 | 315.4 | 8/10 |
| Baseline | 2 | 0.6125 | 2.379 | 243.6 | 262.0 | 1/10 |
| LayerNorm | 0 | **0.5737** | 2.245 | 282.4 | 337.4 | 1/10 |
| LayerNorm | 1 | 0.5789 | **2.230** | 287.7 | 357.5 | 2/10 |
| LayerNorm | 2 | 0.5794 | 2.265 | **238.1** | **233.6** | 0/10 |

Across three seeds, LayerNorm averages 0.5773 validation loss and 2.247 mm
position L1, compared with baseline averages of 0.6007 and 2.338 mm. Mean
rollout EEF deviation is similar (269.4 mm LayerNorm, 271.9 mm baseline), and
mean final deviation favors LayerNorm (309.5 mm vs 326.1 mm). Limit-violation
episodes total 3/30 for LayerNorm and 10/30 for baseline, driven largely by
baseline seed 1. No run was marked unstable. These small-sample, teacher-forced
results support LayerNorm as the better candidate, but do not demonstrate
closed-loop task success or real-robot safety.

## Visual closed-loop prototype

Stage 06 now has an opt-in visual closed-loop smoke mode. `--allow-virtual-camera-proxy`
enables an uncalibrated MuJoCo overview camera and an end-effector-tracking
view; both are resized to the policy's training dimensions and fed with live
simulator proprioception. Stage 06 can optionally add an uncalibrated proxy
table, coffee-machine block, cup, button, and goal marker with
`--coffee-proxy-scene`. The geometry and cameras are not calibrated to HYDRA,
so the images differ substantially from training. Use this only to inspect
rendering and inference wiring, not to report policy performance. A meaningful
task test still requires calibrated object/camera geometry and matching
simulator data for retraining.

The first visual smoke run completed 19 steps for episode 280 without
instability or joint-limit violations, but its six-iteration initialization
IK residual was 1.62, so those tracking numbers were invalid. After switching
initialization to the transfer diagnostic's 60-iteration IK budget and fixing
transition alignment, the 20-step rerun reached a 0.00007 initial IK residual.
It had 53.5 mm mean and 125.2 mm final EEF deviation, with joint-limit
violations on 25% of steps and no instability. This confirms the rendered
views and policy inference run end to end; it is still only a short proxy-scene
smoke test, not task performance.

The first proxy-scene rollout also completed 20 steps, with 0.00007 initial IK
residual, 53.7 mm mean deviation, 123.2 mm final deviation, and 25% joint-limit
violations; it was stable. That output predates the latest change making the
cup a movable free body. Stage 06 now also logs whether the proxy cup is inside
the goal marker while resting near table height. This geometric condition is
only a scene diagnostic, not a coffee-task success condition.

The movable-cup proxy rollout completed 60 steps. The cup remained at its
starting location, about 0.50 m from the goal marker; the policy did not move
it. Mean EEF deviation was 186.1 mm, final deviation 386.4 mm, and joint-limit
violations occurred on 30% of steps; the run was not marked unstable. Because
the camera views and object geometry are uncalibrated and unlike HYDRA training
images, this only confirms the proxy scene runs. It does not establish that the
policy can or cannot perform the coffee task.

The proxy scene now defines a staged diagnostic: the cup must settle in the
marked brew region, the EEF must touch the machine button within 5 cm, and the
cup must remain there for 3 simulated seconds. Stage 06 records these signals
as `proxy_task_success`; they are hand-built scene rules, not a HYDRA task label
or evidence of real coffee preparation.

The 100-step proxy task rollout did not move the cup to the brew marker or
touch the button. It had 284.1 mm mean and 550.3 mm final EEF deviation,
26% joint-limit violations, and no instability. The cup remained 0.269 m from
the target; proxy task success was false. Stage 06 now supports
`--save-visual-debug-images`, which saves the episode's first recorded camera
pair and virtual MuJoCo camera pair under `results/figures/visual_proxy_debug/`
to inspect the visual domain gap before doing more proxy rollouts.

The saved image comparison showed the tracking-camera fallback faced the
robot hand instead of looking from the wrist toward the workspace. The proxy
MJCF now includes a camera attached to the hand that points outward along the
gripper axis; Stage 06 uses it when present. Re-save the debug image pair and
inspect it before interpreting another proxy-task run.

The five-episode teacher-forced rollout for `full30_layernorm_seed0` had mean
EEF deviation 293.7 mm and mean final deviation 342.0 mm. Against the earlier
same-episode baseline rollout (`coffee_random_n50_seed0_fast`), mean EEF
deviation changed from 296.0 to 293.7 mm and final deviation from 346.7 to
342.0 mm: a small improvement. Joint-limit violations appeared in 1/5 episodes
(mean per-episode violation rate 3.46%, with 17.29% in the affected episode),
versus 3/5 baseline episodes. Neither run was marked unstable. This is
teacher-forced simulator tracking, not closed-loop task success; the small
sample and historical baseline comparison are not enough to establish a
reliable gain.

### Earlier 10-epoch screening results

| Method | Best validation loss | Position L1 (mm) | Best epoch |
|---|---:|---:|---:|
| Baseline, 10 epochs | 0.6547 | 2.524 | 10 |
| Smaller head, 10 epochs | 0.6772 | 2.622 | 10 |
| Color jitter, 10 epochs | 0.6577 | 2.517 | 10 |

The smaller head is worse than baseline so far by 0.0226 validation loss and
0.098 mm position L1. Color jitter is slightly better than baseline by 0.0030
validation loss and 0.006 mm position L1. All three validation curves were
still improving at epoch 10, so this is only a short-budget screening signal.

Stage 05 now prints a combined overall-series and current-epoch progress bar.
Pass `--series-name screening --series-index N --series-total 8` to each run;
the bar estimates total progress from the configured epoch cap. The recorder
still reports completed methods after each saved result.

After each screening run, generate its loss plot with:

```powershell
python scripts/plot_policy_loss.py results/policies/<run_id>
```

Only promote candidates that improve validation loss **and** do not show a
larger train/validation gap or worse position L1. Repeat the candidate and a
matching baseline at the full 30-epoch budget; then repeat promising full runs
with another model seed. Short screening cannot establish robustness.

Early stopping already has a within-run check: compare best and final rows in
`train_log.csv`. To measure the value of stopping compute, compare wall time
and best-checkpoint quality against a fixed-epoch run; the selected checkpoint
is restored to the best validation epoch either way.

## Reliability and task evaluation limits

The current held-out set is different for each selected subset, and each model
has only one training seed. For stronger comparison, choose one common test
episode set excluded from every model's training episodes, evaluate every
checkpoint on that same set, and repeat promising settings with multiple model
seeds. Report mean and variation across seeds.

EEF deviation is a trajectory-tracking metric, not task success. Gripper-event
metrics focus evaluation near potentially important moments, but the dataset
does not label whether an object was actually grasped or released. Actual task
success needs a simulator scene with the objects, rendered camera observations,
and an explicit completion condition (for example, the cup is placed and the
pour/serve stage is completed). Until then, treat event metrics as diagnostics.
