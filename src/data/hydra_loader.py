"""Read the raw Stanford HYDRA dataset (LeRobot v3.0 parquet + video + meta).

The single place that knows the raw on-disk layout. Everything downstream
addresses data by ``episode_id`` and gets back plain numpy arrays, so swapping
in another OpenX dataset should only touch this file.

``source`` is either a local directory (``data/raw/stanford_hydra_dataset``) or
a hub URI (``hf://datasets/lerobot/stanford_hydra_dataset``). The hub form lets
characterization run before the local download finishes, and is what
``notebooks/EDA.py`` uses.

Nothing here ever writes to the raw dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

STATE_COL = "observation.state"
ACTION_COL = "action"
EPISODE_COL = "episode_index"
FRAME_COL = "frame_index"
TASK_COL = "task_index"

_HF_PREFIX = "hf://datasets/"


def _is_hub(source) -> bool:
    return str(source).startswith(_HF_PREFIX)


def _repo_id(source) -> str:
    return str(source)[len(_HF_PREFIX):].strip("/")


def data_shard_paths(source) -> list[str]:
    """Every data shard under `source`, sorted.

    One shard holds MANY episodes concatenated, and there is more than one
    shard -- never assume `file-000.parquet` is the whole dataset.
    """
    if _is_hub(source):
        from huggingface_hub import list_repo_files

        repo = _repo_id(source)
        files = list_repo_files(repo_id=repo, repo_type="dataset")
        shards = sorted(
            f for f in files if f.startswith("data/") and f.endswith(".parquet")
        )
        if not shards:
            raise FileNotFoundError(f"No data/*.parquet shards in hub repo {repo!r}")
        return [f"{_HF_PREFIX}{repo}/{f}" for f in shards]

    root = Path(source)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset not found at {root}. Download it first -- see data/raw/README.md."
        )
    shards = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not shards:  # tolerate a flatter layout
        shards = sorted((root / "data").rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No data/**/*.parquet shards under {root}")
    return [str(p) for p in shards]


def load_info(source) -> dict:
    """meta/info.json -- fps, totals, feature schema."""
    if _is_hub(source):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=_repo_id(source), repo_type="dataset", filename="meta/info.json"
        )
    else:
        path = Path(source) / "meta" / "info.json"
    with open(path) as f:
        return json.load(f)


def load_frames(source, columns: list[str] | None = None) -> pd.DataFrame:
    """Concatenate every data shard into one frame-level DataFrame.

    Pass `columns` to avoid pulling image/video columns into memory; the
    default keeps only what the metrics and the BC policy need.
    """
    if columns is None:
        columns = [EPISODE_COL, FRAME_COL, TASK_COL, STATE_COL, ACTION_COL]

    shards = data_shard_paths(source)
    parts = []
    for shard in shards:
        part = pd.read_parquet(shard)
        keep = [c for c in columns if c in part.columns]
        missing = set((EPISODE_COL, STATE_COL, ACTION_COL)) - set(keep)
        if missing:
            raise KeyError(
                f"{shard} is missing required column(s) {sorted(missing)}; "
                f"it has {list(part.columns)}"
            )
        parts.append(part[keep])

    frames = pd.concat(parts, ignore_index=True)
    if FRAME_COL in frames.columns:
        frames = frames.sort_values([EPISODE_COL, FRAME_COL], kind="stable")
    return frames.reset_index(drop=True)


def load_tasks(source) -> pd.DataFrame | None:
    """meta/tasks.parquet (v3.0 replaced the old tasks.jsonl). None if absent."""
    try:
        if _is_hub(source):
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                repo_id=_repo_id(source),
                repo_type="dataset",
                filename="meta/tasks.parquet",
            )
        else:
            path = Path(source) / "meta" / "tasks.parquet"
            if not Path(path).exists():
                return None
        return pd.read_parquet(path)
    except Exception:
        return None


def build_episode_index(frames: pd.DataFrame) -> pd.DataFrame:
    """Raw per-episode metadata only -- no derived metrics.

    Columns: episode_id, task_index, num_frames. This is the shape
    `data/processed/episodes.csv` takes, and what `HydraSubset` reads.
    """
    grouped = frames.groupby(EPISODE_COL)
    index = pd.DataFrame(
        {
            "episode_id": grouped.size().index,
            "num_frames": grouped.size().to_numpy(),
        }
    )
    if TASK_COL in frames.columns:
        index["task_index"] = grouped[TASK_COL].first().to_numpy()
    return index.reset_index(drop=True)


def episode_arrays(frames: pd.DataFrame, episode_id: int) -> dict:
    """One episode as plain float32 arrays: state (T, 8), action (T, 7)."""
    episode = frames[frames[EPISODE_COL] == episode_id]
    if len(episode) == 0:
        raise ValueError(f"Episode {episode_id} not found.")
    if FRAME_COL in episode.columns:
        episode = episode.sort_values(FRAME_COL, kind="stable")
    return {
        "episode_id": int(episode_id),
        "state": np.stack(episode[STATE_COL].to_numpy()).astype(np.float32),
        "action": np.stack(episode[ACTION_COL].to_numpy()).astype(np.float32),
        "frame_index": (
            episode[FRAME_COL].to_numpy()
            if FRAME_COL in episode.columns
            else np.arange(len(episode))
        ),
    }


def load_episodes(frames: pd.DataFrame, episode_ids) -> list[dict]:
    """`episode_arrays` for each requested episode, in the order given."""
    return [episode_arrays(frames, int(e)) for e in episode_ids]


def describe_action_space(frames: pd.DataFrame, max_episodes: int = 20) -> dict:
    """Evidence for whether `action` is an absolute EEF pose or a delta.

    HYDRA's metadata names the action dimensions `motor_0..motor_6`, which says
    nothing about their semantics -- but the rollout controller has to know.
    This compares each action against the state and against the state's
    first difference:

      * `corr_with_state_delta` high  -> action is a DELTA (a velocity command)
      * `corr_with_state` high        -> action is an ABSOLUTE target pose

    Print this before setting `action_mode` in configs/policy/*.yaml.
    """
    episode_ids = frames[EPISODE_COL].unique()[:max_episodes]
    acts, states, state_deltas = [], [], []
    for episode_id in episode_ids:
        episode = episode_arrays(frames, episode_id)
        action, state = episode["action"], episode["state"]
        n = min(len(action), len(state)) - 1
        if n < 2:
            continue
        acts.append(action[:n])
        states.append(state[:n])
        state_deltas.append(np.diff(state, axis=0)[:n])

    action = np.concatenate(acts)
    state = np.concatenate(states)
    state_delta = np.concatenate(state_deltas)
    shared = min(action.shape[1], state.shape[1])

    def per_dim_corr(a, b):
        out = []
        for i in range(shared):
            x, y = a[:, i], b[:, i]
            if x.std() < 1e-9 or y.std() < 1e-9:
                out.append(float("nan"))
            else:
                out.append(float(np.corrcoef(x, y)[0, 1]))
        return out

    corr_state = per_dim_corr(action, state)
    corr_delta = per_dim_corr(action, state_delta)

    with np.errstate(invalid="ignore"):
        mean_abs_state = float(np.nanmean(np.abs(corr_state)))
        mean_abs_delta = float(np.nanmean(np.abs(corr_delta)))

    return {
        "n_episodes_sampled": int(len(episode_ids)),
        "action_dim": int(action.shape[1]),
        "state_dim": int(state.shape[1]),
        "action_mean": action.mean(axis=0).round(4).tolist(),
        "action_std": action.std(axis=0).round(4).tolist(),
        "action_min": action.min(axis=0).round(4).tolist(),
        "action_max": action.max(axis=0).round(4).tolist(),
        "corr_with_state": [round(c, 3) for c in corr_state],
        "corr_with_state_delta": [round(c, 3) for c in corr_delta],
        "suggested_action_mode": (
            "delta" if mean_abs_delta > mean_abs_state else "absolute"
        ),
        "evidence": (
            f"mean|corr| vs state={mean_abs_state:.3f}, "
            f"vs state_delta={mean_abs_delta:.3f}"
        ),
    }
