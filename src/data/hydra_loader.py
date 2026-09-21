"""Read the raw Stanford HYDRA dataset (LeRobot v3.0 parquet + video + meta).

Intended responsibility
-----------------------
The single place that knows the raw on-disk layout, so no other module has to:

* resolve ``meta/info.json`` (fps, totals, feature schema)
* list and concatenate *every* ``data/chunk-*/file-*.parquet`` shard -- one
  shard holds many episodes, and there is more than one shard
* read ``meta/tasks.parquet`` and ``meta/episodes/*.parquet``
* resolve which video file and timestamp range holds a given episode's clip
  (``videos/{camera_key}/{chunk_index,file_index,from_timestamp,to_timestamp}``)

Everything downstream should address data by ``episode_id`` and get back plain
numpy arrays, so that swapping in another OpenX dataset touches only this file.

Status: not implemented yet. The working versions of this logic currently live
in the Step 0 / video-resolution cells of ``notebooks/EDA.py`` (which reads from
the HuggingFace hub) and in ``src.data.subset.HydraSubset.load_episode`` (which
reads from a local parquet file). Consolidate them here as part of
``scripts/01_prepare_dataset.py``.
"""
