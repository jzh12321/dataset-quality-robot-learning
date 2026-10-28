"""Shared Push-T data loading: the parquet table and the decoded frame cache."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "lerobot/pusht"
VIDEO = "videos/observation.image/chunk-000/file-000.mp4"
DATA = "data/chunk-000/file-000.parquet"
SCALE = 512.0


def load_table() -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(REPO, repo_type="dataset", filename=DATA))


def decode_frames(cache_dir: Path, needed: set[int], table: pd.DataFrame,
                  image_size: int) -> dict[int, np.ndarray]:
    """Decode the needed episodes, caching each to its own .npy.

    All episodes share one mp4 whose frames follow the table's global row order,
    so one sequential pass beats seeking per episode.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames: dict[int, np.ndarray] = {}
    missing = []
    for episode in sorted(needed):
        path = cache_dir / f"ep{episode:04d}.npy"
        if path.exists():
            frames[episode] = np.load(path)
        else:
            missing.append(episode)
    if not missing:
        return frames

    print(f"  decoding {len(missing)} episodes from video ...", flush=True)
    rows = table.sort_values("index")
    episode_of = rows["episode_index"].to_numpy()
    wanted = set(missing)
    buckets: dict[int, list[np.ndarray]] = {e: [] for e in wanted}
    capture = cv2.VideoCapture(hf_hub_download(REPO, repo_type="dataset", filename=VIDEO))
    if not capture.isOpened():
        raise RuntimeError("could not open the Push-T video")
    try:
        for global_index in range(len(rows)):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"video ended early at frame {global_index}")
            episode = int(episode_of[global_index])
            if episode in wanted:
                frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
                buckets[episode].append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    for episode, stack in buckets.items():
        array = np.asarray(stack, dtype=np.uint8)
        np.save(cache_dir / f"ep{episode:04d}.npy", array)
        frames[episode] = array
    return frames
