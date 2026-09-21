"""Episode-level validation: which episodes are usable, and why not.

Intended responsibility
-----------------------
Given the raw dataset, decide per episode whether it can be used, and record
the reason when it cannot -- e.g. too few frames, missing or NaN
``action`` / ``observation.state`` rows, duplicate ``(episode_index,
frame_index)`` pairs, a missing video segment, or a length far outside the task
distribution.

Consumed by ``scripts/01_prepare_dataset.py``, which writes the accepted
episodes to ``data/processed/episodes.csv`` and the rejected ones, with their
reason, to ``data/processed/excluded_episodes.csv``. Exclusion is a recorded
decision, never an in-place edit of the raw data.

Status: not implemented yet. The duplicate-identifier and null checks in
``notebooks/EDA.py`` (Steps 2-3) are the starting point.
"""
