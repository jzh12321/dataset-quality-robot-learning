"""Our dataset-quality scorer: predict policy performance from dataset features.

Responsibility
--------------
Fit and evaluate a model over rows of ``(pre-training features X_i -> policy
losses y_i)``. Stage 08 builds these rows from the experiment results table:
X includes subset characteristics and model settings, while y contains training
and validation loss at the best-validation checkpoint. Rollout results are
reported separately and are not scorer inputs because they are unavailable
before policy training.

Held-out splits are by subset, task, or dataset -- not by row -- since subsets
drawn from the same task share episodes.

The dataset builder is ``scripts/08_build_scorer_dataset.py``. Scorer fitting
and held-out evaluation remain future stages; the planned subset experiment is
small and overlapping, so it is not enough by itself for a reliable scorer.
"""
