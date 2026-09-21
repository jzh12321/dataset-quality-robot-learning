"""Our dataset-quality scorer: predict policy performance from dataset features.

Intended responsibility
-----------------------
Fit and evaluate a model over rows of ``(subset features X_i -> observed policy
performance y_i)``, where X comes from ``results/characterization/subset_metrics/``
and y from ``results/evaluations/``.

Held-out splits are by subset, task, or dataset -- not by row -- since subsets
drawn from the same task share episodes.

Used by ``scripts/09_train_scorer.py`` and ``scripts/10_evaluate_scorer.py``.
Not implemented yet.
"""
