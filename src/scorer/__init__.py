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

The dataset builder for the HYDRA side is ``scripts/08_build_scorer_dataset.py``.
On Push-T the rows come from ``scripts/21_pusht_scorer_sweep.py`` instead, and
both fitting and held-out evaluation are done: ``scripts/24_pusht_export_scorer.py``
fits ``DatasetScorer`` over 96 rows, compares it against chance and against a
batch it never saw, and saves it to ``results/scorer/pusht_scorer.json``.

The warning that stood here -- that a small overlapping subset experiment is not
enough for a reliable scorer -- was correct, and it is why the first 40-subset
attempt found nothing that replicated. What fixed it was varying subset size, so
the subsets differ from one another by more than which 50 of 166 episodes they
happened to draw.
"""

from .dataset_scorer import DatasetScorer  # noqa: F401
