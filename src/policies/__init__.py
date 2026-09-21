"""Robot policy architectures and their training loops.

Intended responsibility
-----------------------
Train a policy on whatever episodes a subset definition names, and save a
checkpoint plus the config, subset ID and seed needed to reproduce it.

Policy code must not know how a subset was chosen -- it receives episode IDs
and nothing else. That is what keeps subset construction and policy training
independent.

Used by ``scripts/05_train_policy.py``. Not implemented yet.
"""
