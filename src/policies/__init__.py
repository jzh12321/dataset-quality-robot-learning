"""Robot policy architectures and their training loops.

Trains a policy on whatever episodes a subset definition names, and saves a
checkpoint plus the config, subset ID and seed needed to reproduce it.

Policy code never learns how a subset was chosen -- it receives episode IDs and
nothing else. That is what keeps subset construction and policy training
independent, so a performance difference between two runs is attributable to
the data rather than to the model.

* ``mlp_bc`` -- baseline behavior cloning: MLP over one state -> 7-D EEF action.
* ``gaussian_bc`` -- predicts a diagonal Gaussian over continuous actions.
* ``mixture_density_bc`` -- predicts a multimodal Gaussian mixture.
* ``recurrent_bc`` -- GRU policy over state histories.
* ``vision_bc`` -- convolutional image-to-action architecture template.
* ``transformer_bc`` -- attention policy over state histories.

The alternative modules are architecture templates; stage 05/06 currently use
only ``mlp_bc`` and do not automatically train or load those alternatives.

Used by ``scripts/05_train_policy.py``.
"""

from .mlp_bc import MLPPolicy, load_checkpoint, save_checkpoint, train_bc

__all__ = ["MLPPolicy", "train_bc", "save_checkpoint", "load_checkpoint"]
