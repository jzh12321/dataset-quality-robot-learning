# Behavior-cloning subset pilot

## Goal and setup

Compare how demonstration subset choice relates to a fixed visual behavior-cloning policy. The policy receives the main and wrist RGB cameras (64 x 80) plus seven robot-state values, and predicts position delta, relative rotation in 6D, and gripper command.

All six runs used task 0 (coffee), 50 selected episodes, an episode-level 40/10 train/validation split, configured seed 0, hidden sizes [256, 128], dropout 0.1, AdamW weight decay 0.0001, batch size 128, learning rate 0.0001, up to 30 epochs, and patience 5. Important reproducibility caveat: the old script seeded torch after constructing the model, so initial weights were not reliably matched despite the recorded seed. New Stage 05 runs seed before model construction. The subset metrics were characterized before training. Lower temporal smoothness means smoother actions; higher action diversity means greater action variance.

## Planned subsets — all complete

| Dataset | Selection |
|---|---|
| `coffee_smooth_diverse_n50` | Smooth / diverse metric corner |
| `coffee_smooth_lowdiv_n50` | Smooth / low-diversity metric corner |
| `coffee_rough_diverse_n50` | Rough / diverse metric corner |
| `coffee_rough_lowdiv_n50` | Rough / low-diversity metric corner |
| `coffee_random_n50_seed0` | Random sample, selection seed 0 |
| `coffee_random_n50_seed1` | Random sample, selection seed 1 |

## Result artifacts

- Full result table: `results/subset_experiment_results_template.csv`
- Six-row numeric scorer-data table: `results/scorer/scorer_dataset.csv` (data pipeline output only; no scorer trained)
- Rollout summaries: `results/evaluations/<run_id>.json`
- Main analysis: `results/subset_experiment_analysis.md`
- Gripper-event proxy metrics: `results/evaluations/gripper_event_metrics.csv`
- Human-readable changes/results log: `EXPERIMENT_LOG.md`
- Model-improvement and ablation plan: `results/model_improvement_plan.md`

Training checkpoints are saved at `results/policies/<run_id>/policy.pt`, with the resolved config, selected episodes, and epoch loss curve beside them.

## Main conclusion and limitations

The validation losses ranged from 0.583 to 0.726. The lowest was the smooth/low-diversity subset; the highest was rough/diverse. These are descriptive results from one task and not reliably seed-matched initializations, so they do not show that smoothness or diversity caused the differences. Every run had a lower per-step validation position error than its stay-put baseline, but the mean teacher-forced EEF path deviation across runs was about 279 mm. The rollout is not a task-completion evaluation.

The scorer should not be trained from six rows. A more reliable comparison needs a common test set excluded from every training subset and repeated model seeds. Actual coffee-task success needs a simulator scene with task objects, rendered camera observations, and a completion condition.

## Next experiments

Optional controlled ablations (dropout, weight decay, LayerNorm, BatchNorm, color augmentation, and image size) are prepared in `configs/policy/vision_ablate_*.yaml` and `configs/policy/vision_subset_96x128.yaml`. They have not been trained. The baseline configuration remains `configs/policy/vision_subset_fast.yaml`; keep subset and model seed fixed and change one setting at a time. See `results/model_improvement_plan.md` for commands and cautions.
