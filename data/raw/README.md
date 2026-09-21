# Raw data (read-only)

Put the original Stanford HYDRA dataset here:

```
data/raw/stanford_hydra_dataset/
├── data/chunk-000/file-000.parquet   # many episodes per shard, several shards
├── meta/info.json                    # fps, totals, feature schema
├── meta/tasks.parquet
├── meta/episodes/*.parquet           # per-episode video file/timestamp pointers
└── videos/<camera_key>/chunk-000/file-000.mp4
```

Download (LeRobot v3.0 format, `lerobot/stanford_hydra_dataset`):

```bash
hf auth login
hf download lerobot/stanford_hydra_dataset --repo-type dataset \
  --local-dir data/raw/stanford_hydra_dataset
```

Rules:

- **Never modify anything in this directory.** Episodes are excluded by
  recording them in `data/processed/excluded_episodes.csv`, not by deleting
  files here.
- **Never commit it.** `.gitignore` excludes `data/raw/*` except this file.
- Subsets reference episodes by ID; no episode is ever copied out of here.

`notebooks/EDA.py` currently streams the same dataset straight from the
HuggingFace hub instead of reading this directory, so EDA works before the
download finishes.
