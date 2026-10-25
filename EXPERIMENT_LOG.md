# Behavior Cloning Experiment Log

This file records the current policy design, pipeline changes, and the completed subset training results. It is intended as a readable project history; the full machine-readable results are in `results/subset_experiment_results_template.csv`.

## Why this experiment was done

The original proprioception-only behavior-cloning pilot overfit: training loss continued to improve while validation loss remained higher or worsened. The lecture asks us to connect the policy input to what the robot can observe and to compare subsets with different smoothness and diversity. The vision policy therefore uses the HYDRA camera streams and robot state, and the experiment holds the model and training settings fixed while changing the 50-episode subset.

## Policy input and output

At timestep *t*, the policy receives:

- Main RGB camera image, resized to 64 x 80.
- Wrist RGB camera image, resized to 64 x 80.
- Seven-dimensional robot state: end-effector position, orientation values, and gripper width (the constant/dead state component is dropped).

Two CNN encoders process the images; an MLP encodes the robot state. Their features are concatenated and passed to a shared policy head.

The policy predicts a 10-value **relative action target**: 3D position change, 6D continuous relative rotation, and gripper command. Position targets are derived from successive recorded robot states rather than the raw commanded position deltas, because the recorded commands do not accurately represent the arm's achieved motion. The 6D rotation representation avoids the discontinuity in Euler angles.

Camera frames are decoded and aligned with state/action records by episode and frame. They are resized and cached so later training runs do not have to repeatedly decode the full videos. Training and validation are split by whole episode (40 train, 10 validation), keeping neighboring frames from an episode out of both splits.

## Code and pipeline changes

- Added `src/policies/vision_bc.py`: two-camera CNN encoders, state fusion, output normalization, training, and checkpoint support.
- Added `src/data/vision_dataset.py`: synchronized camera/state/target samples, image resizing, caching, and video-segment boundary fallback.
- Updated `scripts/05_train_policy.py` and checkpoint loading/rollout plumbing to support the vision policy while retaining the numeric MLP baseline.
- Updated `scripts/06_rollout_policy.py` and `scripts/07_evaluate_rollouts.py` to save and summarize simulator tracking, IK, instability, and joint-limit metrics. These rollouts are teacher-forced tracking checks, not task-success trials.
- Added `scripts/record_policy_result.py` to fill the experiment CSV from saved checkpoints, subset metrics, and rollout evaluations.
- Added `scripts/08_build_scorer_dataset.py` to produce numeric inputs and training/validation loss targets for a future dataset-quality scorer. This builds the table only; it does not train a scorer.
- Added `scripts/11_analyze_experiments.py` and `results/subset_experiment_analysis.md` to summarize completed runs without retraining.
- Added a `--epochs` override to Stage 05 and `scripts/14_record_screening_result.py` with a separate `results/model_screening_results.csv` so short ablation runs can be compared without mixing them into the completed subset table.
- Added `configs/policy/vision_subset_fast.yaml` for a common comparison setup: 64 x 80 images, hidden sizes [256, 128], dropout 0.1, batch size 128, learning rate 0.0001, weight decay 0.0001, up to 30 epochs, early stopping patience 5, and model seed 0.
- Added six 50-episode coffee subset definitions and Stage 04 characterizations: smooth/diverse, smooth/low-diversity, rough/diverse, rough/low-diversity, and two random controls.
- Added exploratory policy modules for Gaussian, mixture-density, recurrent, and transformer BC. The six results below are from the vision BC model, not those alternative policy types.

## Completed results

All six runs used the same vision model and episode split rule, and recorded configured model seed 0. A reproducibility issue was found afterward: the old training script set the torch seed after model construction, so initial weights were not reliably controlled. New runs now seed before constructing the model. Treat the original six as a pilot, not a strictly seed-matched comparison. Smoothness is mean distance between consecutive action vectors (lower is smoother); diversity is action variance (higher is more diverse). Losses are normalized policy losses. Position L1 and EEF deviation are in millimeters.

| Dataset subset | Smoothness | Diversity | Train loss | Validation loss | Best epoch | Validation position L1 | Mean rollout EEF deviation | Final deviation | Joint-limit violation rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Smooth, diverse | 0.03371 | 0.03557 | 0.572 | 0.711 | 29 | 2.20 | 265.0 | 311.7 | 0.000 |
| Smooth, low-diversity | 0.03211 | 0.03333 | 0.584 | 0.583 | 28 | 2.15 | 294.7 | 406.6 | 0.018 |
| Rough, diverse | 0.04194 | 0.03597 | 0.551 | 0.726 | 30 | 2.44 | 245.8 | 288.0 | 0.000 |
| Rough, low-diversity | 0.03951 | 0.03398 | 0.586 | 0.691 | 22 | 2.47 | 321.4 | 415.0 | 0.020 |
| Random, seed 0 | 0.03776 | 0.03494 | 0.573 | 0.595 | 27 | 2.32 | 296.0 | 346.7 | 0.048 |
| Random, seed 1 | 0.03693 | 0.03473 | 0.560 | 0.651 | 30 | 2.29 | 250.2 | 288.5 | 0.000 |

Each rollout evaluated five held-out episodes. Across all six runs, mean teacher-forced EEF deviation was about **278.9 mm**. Every run beat its stay-put baseline on per-step validation position L1, but the large rollout deviations show that good per-step validation error did not translate into sustained trajectory tracking.

## What the results suggest

The smooth/low-diversity subset had the lowest validation loss (0.583), while the rough/diverse subset had the highest (0.726). This is a descriptive comparison from one model seed and one task. The two random subsets also differ from each other, showing that subset choice and episode sampling matter. We cannot claim that smoothness or diversity caused these outcomes from six runs; repeat promising comparisons with additional seeds and ideally tasks.

The rollout deviation measures how far the simulated end-effector tracking diverges from recorded demonstration poses. It is **not** a coffee-task completion or real-robot success rate. HYDRA's coffee environment is not currently represented by the MuJoCo scene, and the current visual policy rollout does not receive rendered camera images in closed loop.

## Scorer status and next work

The scorer dataset now has six rows mapping pre-training subset/model attributes to training and validation loss. Six rows are enough to confirm the data-generation path, but not enough to train and evaluate a reliable scorer. Avoid a random row split because subsets from the same task can share episodes; a useful scorer needs more independent subsets/tasks and repeated policy seeds, with evaluation held out by subset/task/dataset.

## Additional no-retraining diagnostics

`scripts/12_analyze_gripper_events.py` analyzes already-saved rollout files. It measures EEF tracking error at the demonstration's open/close command transitions and whether the predicted gripper command matches the demonstration at those frames. The output is `results/evaluations/gripper_event_metrics.csv`. Across the six main runs, event-frame EEF error remains large (roughly 247–319 mm), and exact-frame gripper-command agreement is inconsistent. This may help identify grasp/release timing problems, but it is not a task-success score: rollouts are teacher-forced, and the dataset does not label object grasp success.

The training logs also let us inspect early stopping without another run. Four runs ended with a validation loss 0.002–0.007 above their best checkpoint; two ended at their best epoch. The best-checkpoint restore therefore avoids keeping a slightly worse final epoch in several runs, but this does not prove dropout or weight decay helped because neither was ablated. Batch normalization, layer normalization, and image augmentation were not used in the six reported runs.

For a later image-size comparison, `configs/policy/vision_subset_96x128.yaml` keeps the fast configuration fixed and changes only image size from 64 x 80 to 96 x 128. Compare it on the same subset, split, and model seed; it has not been trained yet.

The completed six-subset pilot does not require more training to report. The next meaningful technical evaluation is to create a task scene with objects and camera observations, define a coffee-task success criterion, and evaluate the policy closed-loop. For stronger dataset-quality conclusions, repeat the subset comparisons with additional model seeds and tasks.

## Reproduce the experiment

Trained checkpoints are saved as `results/policies/<run_id>/policy.pt`; the
matching `config.json`, subset definition, and per-epoch `train_log.csv` are
saved alongside them.

Train a subset with the common configuration:

```powershell
python scripts/05_train_policy.py --subset data/subsets/coffee/<subset>.json --config configs/policy/vision_subset_fast.yaml --run-id <run_id>
```

Then roll out, record, and refresh summaries:

```powershell
python scripts/06_rollout_policy.py --run results/policies/<run_id> --episodes 5 --model-path <path-to-panda.xml>
python scripts/07_evaluate_rollouts.py --run-id <run_id>
python scripts/record_policy_result.py --run-id <run_id>
python scripts/08_build_scorer_dataset.py
python scripts/11_analyze_experiments.py
```
