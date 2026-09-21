"""Reading the raw dataset and defining episode collections.

Nothing in here ever writes to ``data/raw/``.

* ``hydra_loader`` -- read the raw LeRobot-format HYDRA dataset.
* ``validation``   -- decide whether an episode is usable.
* ``subset``       -- select episodes and persist subset definitions.
"""
