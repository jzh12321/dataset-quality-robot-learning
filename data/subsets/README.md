# Subset definitions

One directory per task, one JSON file per subset. A subset file is the *only*
record of which episodes it contains -- no episode data is copied here.

Directory names map to the HYDRA task indices as follows (from the task map in
`notebooks/EDA.py`; confirm against `meta/tasks.parquet` in stage 01):

| directory | `task_index` | task text     |
| --------- | ------------ | ------------- |
| `coffee/` | 0            | Make coffee   |
| `sorting/`| 1            | Place dishes  |
| `toast/`  | 2            | Make toast    |

Expected shape of a definition file, written by
`src.data.subset.HydraSubset.save_definition` (stage 03):

```json
{
  "name": "coffee_random_n20_seed0",
  "task": "coffee",
  "selection_method": "random",
  "seed": 0,
  "num_episodes": 20,
  "episode_ids": [3, 7, 11]
}
```

The same file is consumed by stage 04 (characterization) and stage 05 (policy
training), which is what makes a characterized subset and a trained subset
provably identical.
