# %% [markdown]
# # Robot Dataset EDA Starter — LeRobot / OpenX format
#
# Built for: "Can dataset characteristics predict downstream robot policy
# performance without requiring policy training?"
#
# Works on Stanford HYDRA and other lerobot-formatted OpenX datasets.
# Uses "# %%" cell markers so you can run this cell-by-cell in VS Code's
# Jupyter/Interactive Window (Python extension) instead of one long script.
#
# BEFORE RUNNING:
#   1. conda activate <your-env-name>
#   2. huggingface-cli login   (or `hf auth login`)
#   3. pip install numpy pandas matplotlib opencv-python scipy huggingface_hub pyarrow

# %%
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
import pip

# ---- CONFIG: change these per dataset ----

DATASET_REPO = "lerobot/stanford_hydra_dataset"

DATASET_NAME = DATASET_REPO.split("/")[-1]


OUT_DIR = Path("./eda_outputs") / DATASET_REPO.replace("/", "__")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Step 0: Discover every file, then load ALL data shards + metadata
#
# This dataset uses LeRobot's v3.0 "file-based" layout, not the older v2.1
# "episode-based" layout. That changes a few things:
#   - data/chunk-000/file-000.parquet holds MANY episodes concatenated
#     together (not one episode per file) — split them apart later using
#     the episode_index column, and don't assume there's only one shard.
#   - meta/tasks.parquet replaces the old meta/tasks.jsonl
#   - videos/{camera_key}/chunk-000/file-000.mp4 also packs many episodes'
#     footage into one file, and the per-episode file/offset pointers in
#     meta/episodes are known to be unreliable on some large v3.0 datasets
#     (see e.g. huggingface.co/datasets/HuggingFaceVLA/libero/discussions/10) —
#     treat meta/episodes as a hint to verify, not a guarantee.
#
# `meta/info.json` still tells you fps, episode/frame counts, and schema.

# %%
from huggingface_hub import list_repo_files

all_files = list_repo_files(repo_id=DATASET_REPO, repo_type="dataset")
data_files = sorted(f for f in all_files if f.startswith("data/") and f.endswith(".parquet"))
video_files = sorted(f for f in all_files if f.endswith(".mp4"))
print(f"Found {len(data_files)} data shard(s) and {len(video_files)} video file(s)")

info_path = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset",
                             filename="meta/info.json")
with open(info_path) as f:
    info = json.load(f)

print("Total episodes (per meta/info.json):", info.get("total_episodes"))
print("Total frames:", info.get("total_frames"))
print("FPS:", info.get("fps"))
print("Feature schema keys:", list(info.get("features", {}).keys()))

# %%
# Load and concatenate EVERY data shard — never assume it's just file-000.
df = pd.concat(
    [pd.read_parquet(f"hf://datasets/{DATASET_REPO}/{f}") for f in data_files],
    ignore_index=True,
)

n_eps = df["episode_index"].nunique() if "episode_index" in df.columns else "n/a"
print("Loaded rows:", len(df), " | unique episodes:", n_eps)
print("=== SAMPLE DATA ===")

print("Action:")
print(df["action"].iloc[0])

print("\nObservation state:")
print(df["observation.state"].iloc[0])

print("\nAction shape:")
print(np.asarray(df["action"].iloc[0]).shape)

print("\nState shape:")
print(np.asarray(df["observation.state"].iloc[0]).shape)

print("=== FEATURE DEFINITIONS ===")

for name, feature in info.get("features", {}).items():
    print(f"\n{name}")
    print(feature)
# %% [markdown]
# ## Step 1: Total entries and column types

# %%
print(df.shape)          # (n_rows, n_columns)
print(df.dtypes)
df.head()

# %% [markdown]
# ## Step 2: Missing values

# %%
null_counts = df.isnull().sum()
print(null_counts[null_counts > 0] if null_counts.sum() else "No null values found.")

# %% [markdown]
# ## Step 3: Duplicate entries
# For robot data, a more meaningful duplicate check than `df.duplicated()`
# alone is: are there repeated (episode_index, frame_index) pairs? That
# usually signals a data pipeline bug rather than a coincidence.

# %%
# Check for duplicate episode/frame identifiers

print("Number of rows:", len(df))

if {"episode_index", "frame_index"}.issubset(df.columns):
    duplicate_pairs = df.duplicated(
        subset=["episode_index", "frame_index"]
    )

    print(
        "Duplicate (episode_index, frame_index) pairs:",
        duplicate_pairs.sum()
    )

    # Show the duplicated identifiers if any exist
    if duplicate_pairs.any():
        print("\nDuplicated frame identifiers:")
        print(
            df.loc[
                duplicate_pairs,
                ["episode_index", "frame_index"]
            ].head(20)
        )
else:
    print("episode_index and/or frame_index columns are missing.")
# %% [markdown]
# ## Step 4: Distribution of numeric data (univariate + pairwise)
# `action` and `observation.state` are usually stored as fixed-length
# vectors in a single column. We expand them into one column per
# dimension so matplotlib/pandas can plot each one.

# %%
def expand_vector_column(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    """Turn a column of equal-length arrays into one column per dimension."""
    if col not in frame.columns:
        return pd.DataFrame(index=frame.index)
    stacked = np.stack(frame[col].to_numpy())
    return pd.DataFrame(
        stacked, index=frame.index,
        columns=[f"{col}_{i}" for i in range(stacked.shape[1])]
    )

action_dims = expand_vector_column(df, "action")
state_dims = expand_vector_column(df, "observation.state")

# Univariate: histogram per action dimension
if not action_dims.empty:
    action_dims.hist(figsize=(12, 8), bins=40)
    plt.suptitle("Action dimension distributions")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "action_distributions.png")
    plt.close()

# Pairwise: correlation heatmap between action dimensions
if not action_dims.empty:
    corr = action_dims.corr()
    plt.figure(figsize=(6, 5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=90)
    plt.yticks(range(len(corr)), corr.columns)
    plt.title("Action dimension correlations")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "action_correlations.png")
    plt.close()

# Episode length distribution
if "episode_index" in df.columns:
    ep_lengths = df.groupby("episode_index").size()
    ep_lengths.hist(bins=30)
    plt.title("Episode length (frames)")
    plt.xlabel("frames")
    plt.savefig(OUT_DIR / "episode_length_distribution.png")
    plt.close()
    print(ep_lengths.describe())

# %% [markdown]
# ## Step 5: Count distribution of "categorical" data
# The closest thing to a categorical column here is the task/language
# instruction. Task text lives in meta/tasks.jsonl, keyed by task_index.

# %%
try:
    tasks_path = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset",
                                  filename="meta/tasks.parquet")  # v3.0: parquet, not tasks.jsonl
    tasks = pd.read_parquet(tasks_path)
    print(tasks)

    if "task_index" in df.columns:
        counts = df.drop_duplicates("episode_index")["task_index"].value_counts()
        counts.plot(kind="bar")
        plt.title("Episodes per task_index")
        plt.savefig(OUT_DIR / "episodes_per_task.png")
        plt.close()
        print(counts)
except Exception as e:
    print("No meta/tasks.jsonl found or column missing:", e)

# %% [markdown]
# ## Step 6: "Time series" — per-episode trajectories over time
# There's no daily/monthly calendar here, but each episode IS a time
# series of states/actions. Plot one action dimension across a single
# episode, and overlay several episodes of the same task to compare.

# %%
def plot_episode_trajectory(frame: pd.DataFrame, episode_id: int, col: str, dim: int = 0):
    ep = frame[frame["episode_index"] == episode_id]
    vec = np.stack(ep[col].to_numpy())
    plt.plot(vec[:, dim], label=f"episode {episode_id}")

if "episode_index" in df.columns and "action" in df.columns:
    plt.figure(figsize=(8, 4))
    for ep_id in df["episode_index"].unique()[:5]:
        plot_episode_trajectory(df, ep_id, "action", dim=0)
    plt.title("Action dim 0 across 5 episodes")
    plt.xlabel("frame within episode")
    plt.legend()
    plt.savefig(OUT_DIR / "episode_trajectories_overlay.png")
    plt.close()

# %% [markdown]
# ## Custom dataset-quality metrics (from your project notes)
# These turn qualitative ideas into numbers you can later feed into a
# "predict performance from dataset characteristics" model.

# %%
def temporal_smoothness(vecs: np.ndarray) -> float:
    """Lower = smoother. Mean L2 distance between consecutive action/state vectors."""
    diffs = np.diff(vecs, axis=0)
    return float(np.mean(np.linalg.norm(diffs, axis=1)))

def action_diversity(vecs: np.ndarray) -> float:
    """Higher = more diverse. Mean per-dimension variance."""
    return float(np.mean(np.var(vecs, axis=0)))

def trajectory_redundancy(episode_vecs: list[np.ndarray]) -> float:
    """
    Higher = more redundant. Average cosine similarity between the
    (resampled-to-equal-length) trajectories of a set of episodes.
    """
    if len(episode_vecs) < 2:
        return float("nan")
    target_len = min(len(v) for v in episode_vecs)
    resampled = [v[np.linspace(0, len(v) - 1, target_len).astype(int)].flatten()
                 for v in episode_vecs]
    sims = []
    for i in range(len(resampled)):
        for j in range(i + 1, len(resampled)):
            a, b = resampled[i], resampled[j]
            sims.append(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
    return float(np.mean(sims))

if "episode_index" in df.columns and "action" in df.columns:
    per_episode_metrics = []
    for ep_id, ep_df in df.groupby("episode_index"):
        vecs = np.stack(ep_df["action"].to_numpy())
        per_episode_metrics.append({
            "episode_index": ep_id,
            "n_frames": len(ep_df),
            "temporal_smoothness": temporal_smoothness(vecs),
            "action_diversity": action_diversity(vecs),
        })
    metrics_df = pd.DataFrame(per_episode_metrics)
    metrics_df.to_csv(OUT_DIR / "per_episode_metrics.csv", index=False)
    print(metrics_df.describe())

    all_episode_vecs = [np.stack(g["action"].to_numpy()) for _, g in df.groupby("episode_index")]
    print("Dataset-level trajectory redundancy:", trajectory_redundancy(all_episode_vecs))

# %% [markdown]
# ## Resolve which video file/timestamp actually holds each episode
# meta/episodes has per-episode, per-camera columns following this pattern
# (confirmed against real LeRobot v3.0 datasets):
#   videos/{camera_key}/chunk_index, videos/{camera_key}/file_index,
#   videos/{camera_key}/from_timestamp, videos/{camera_key}/to_timestamp
# This is the ONLY reliable way to find an episode's clip when a camera's
# footage is split across multiple files (as it is here: 4 files for
# observation.images.image, 3 for observation.images.wrist_image).

# %%
episodes_meta_files = sorted(f for f in all_files if f.startswith("meta/episodes/") and f.endswith(".parquet"))
episodes_meta = pd.concat(
    [pd.read_parquet(f"hf://datasets/{DATASET_REPO}/{f}") for f in episodes_meta_files],
    ignore_index=True,
)
print(episodes_meta.columns.tolist())  # inspect real column names before trusting the lookup below

def resolve_episode_video(episode_id: int, camera_key: str):
    """Return (video_filename, from_timestamp, to_timestamp) for one episode's clip."""
    row = episodes_meta[episodes_meta["episode_index"] == episode_id]
    if row.empty:
        raise ValueError(f"No meta/episodes row for episode {episode_id}")
    row = row.iloc[0]
    chunk_col, file_col = f"videos/{camera_key}/chunk_index", f"videos/{camera_key}/file_index"
    from_col, to_col = f"videos/{camera_key}/from_timestamp", f"videos/{camera_key}/to_timestamp"
    missing = [c for c in (chunk_col, file_col, from_col, to_col) if c not in row.index]
    if missing:
        raise KeyError(f"Missing columns {missing} — check the printed column list above for the real names")
    chunk_idx, file_idx = int(row[chunk_col]), int(row[file_col])
    filename = f"videos/{camera_key}/chunk-{chunk_idx:03d}/file-{file_idx:03d}.mp4"
    return filename, float(row[from_col]), float(row[to_col])
# Visualize a trajectory by tracking a point in the camera image
x = 181
y = 88
box_w = 41
box_h = 31
episode_id = 0
camera_key = "observation.images.image"

filename, from_ts, to_ts = resolve_episode_video(episode_id, camera_key)

video_path = hf_hub_download(
    repo_id=DATASET_REPO,
    repo_type="dataset",
    filename=filename
)

cap = cv2.VideoCapture(video_path)

# Start at the beginning of this episode's video segment
cap.set(cv2.CAP_PROP_POS_MSEC, from_ts * 1000)

ok, frame = cap.read()

if not ok:
    print("Could not read video.")
else:
    # Display the first frame
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(8, 5))
    plt.imshow(frame_rgb)
    plt.title(f"Episode {episode_id} — {camera_key}")
    plt.axis("off")
    plt.show()

cap.release()
# %% [markdown]
# ## Trajectory-over-image visualization
# Pulls the CORRECT video clip for the episode (via resolve_episode_video),
# seeks to its start timestamp, and overlays the 2D projected end-effector
# path on top — turns numbers into something visual for your write-up.

# %%
def visualize_trajectory_on_frame(episode_id: int, camera_key: str, xy_cols=(0, 1)):
    try:
        filename, from_ts, _ = resolve_episode_video(episode_id, camera_key)
        video_path = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset", filename=filename)
    except (ValueError, KeyError) as e:
        print("Could not resolve episode video:", e)
        return

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, from_ts * 1000)  # seek to this episode's start
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("Could not read a frame from the video.")
        return

    ep = df[df["episode_index"] == episode_id]
    if ep.empty or "observation.state" not in ep.columns:
        print(f"No state data found for episode {episode_id}.")
        return
    state = np.stack(ep["observation.state"].to_numpy())
    h, w = frame.shape[:2]
    # crude normalization just to get a visible line on the frame —
    # replace with a real camera projection once you know the calibration
    x = np.interp(state[:, xy_cols[0]], (state[:, xy_cols[0]].min(), state[:, xy_cols[0]].max()), (0, w - 1))
    y = np.interp(state[:, xy_cols[1]], (state[:, xy_cols[1]].min(), state[:, xy_cols[1]].max()), (0, h - 1))
    pts = np.stack([x, y], axis=1).astype(np.int32)

    for i in range(1, len(pts)):
        cv2.line(frame, tuple(pts[i - 1]), tuple(pts[i]), (0, 0, 255), 2)

    out_path = OUT_DIR / f"trajectory_episode_{episode_id}.png"
    cv2.imwrite(str(out_path), frame)
    print("Saved:", out_path)

# Example calls — camera_key must match a videos/ folder name exactly,
# e.g. "observation.images.image" or "observation.images.wrist_image"
# visualize_trajectory_on_frame(episode_id=0, camera_key="observation.images.wrist_image")

print("Done. Check the eda_outputs folder for saved figures and per_episode_metrics.csv")

# %% [markdown]
# ## Step 7: Create a standardized dataset summary
#
# This combines the information we already calculated above into one
# dataset-level summary.
#
# The goal is to eventually run this same pipeline on multiple robot
# datasets and compare their characteristics.
#
# These are candidate dataset characteristics, NOT proven measures of
# dataset quality yet.

# %%

# -----------------------------
# Basic dataset information
# -----------------------------

dataset_name = DATASET_NAME

num_frames = len(df)

num_episodes = (
    df["episode_index"].nunique()
    if "episode_index" in df.columns
    else np.nan
)

num_tasks = (
    df["task_index"].nunique()
    if "task_index" in df.columns
    else np.nan
)


# -----------------------------
# Action and state dimensions
# -----------------------------

if "action" in df.columns and len(df) > 0:
    action_dimension = len(df["action"].iloc[0])
else:
    action_dimension = np.nan

if "observation.state" in df.columns and len(df) > 0:
    state_dimension = len(df["observation.state"].iloc[0])
else:
    state_dimension = np.nan


# -----------------------------
# Episode length statistics
# -----------------------------

if "episode_index" in df.columns:
    episode_lengths = df.groupby("episode_index").size()

    average_episode_length = episode_lengths.mean()
    median_episode_length = episode_lengths.median()
    episode_length_std = episode_lengths.std()
else:
    average_episode_length = np.nan
    median_episode_length = np.nan
    episode_length_std = np.nan


# -----------------------------
# Candidate dataset characteristics
# -----------------------------

if "metrics_df" in globals() and not metrics_df.empty:
    mean_temporal_smoothness = (
        metrics_df["temporal_smoothness"].mean()
    )

    mean_action_diversity = (
        metrics_df["action_diversity"].mean()
    )
else:
    mean_temporal_smoothness = np.nan
    mean_action_diversity = np.nan


# trajectory_redundancy was calculated above.
# We calculate it again here so the summary section is self-contained.

if "episode_index" in df.columns and "action" in df.columns:
    all_episode_vecs = [
        np.stack(g["action"].to_numpy())
        for _, g in df.groupby("episode_index")
    ]

    mean_trajectory_redundancy = trajectory_redundancy(
        all_episode_vecs
    )
else:
    mean_trajectory_redundancy = np.nan


# -----------------------------
# Camera information
# -----------------------------

# Look for video-related feature names in the dataset schema.
video_features = []

if "features" in info:
    for feature_name, feature_info in info["features"].items():
        if "video" in feature_name.lower() or "image" in feature_name.lower():
            video_features.append(feature_name)

num_cameras = len(video_features)

# Get action/state metadata from info.json
action_info = info.get("features", {}).get("action", {})
state_info = info.get("features", {}).get("observation.state", {})

action_names = action_info.get("names", {}).get("motors", [])
state_names = state_info.get("names", {}).get("motors", [])

action_fps = action_info.get("fps", np.nan)
state_fps = state_info.get("fps", np.nan)
# -----------------------------
# Create one-row summary table
# -----------------------------

dataset_summary = pd.DataFrame([{
    "dataset": dataset_name,

    # Dataset size
    "frames": num_frames,
    "episodes": num_episodes,

    # Tasks
    "tasks": num_tasks,

    # Robot data
    "action_dimensions": action_dimension,
    "action_names": ", ".join(action_names),
    "action_fps": action_fps,

    "state_dimensions": state_dimension,
    "state_names": ", ".join(state_names),
    "state_fps": state_fps,

    # Episode structure
    "average_episode_length": average_episode_length,
    "median_episode_length": median_episode_length,
    "episode_length_std": episode_length_std,

    # Candidate dataset characteristics
    "temporal_smoothness": mean_temporal_smoothness,
    "action_diversity": mean_action_diversity,
    "trajectory_redundancy": mean_trajectory_redundancy,

    # Camera information
    "num_cameras": num_cameras
}])

# -----------------------------
# Display the summary
# -----------------------------

print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print(dataset_summary.to_string(index=False))


# -----------------------------
# Save the summary
# -----------------------------

summary_path = OUT_DIR / "dataset_summary.csv"

dataset_summary.to_csv(
    summary_path,
    index=False
)

print("\nSaved dataset summary to:")
print(summary_path)


# %% [markdown]
# ## Step 8: Display the detected camera / image features
#
# This gives us a first look at how many visual modalities the dataset
# contains. We should verify these against the actual metadata rather
# than assuming that every image feature represents a separate physical
# camera.

# %%

print("\n" + "=" * 60)
print("DETECTED VISUAL FEATURES")
print("=" * 60)

if video_features:
    for feature in video_features:
        print("-", feature)

    print("\nNumber of detected visual features:", len(video_features))
else:
    print("No image/video features were detected in info.json.")


# %% [markdown]
# ## Step 9: Inspect the dataset summary
#
# This table is the beginning of the standardized dataset profile.
# Eventually, the same columns should be produced for other datasets
# so that we can compare them.

# %%

print(dataset_summary.to_string(index=False))

# %% [markdown]
# ## Step 10: Inspect action and state metadata
#
# We already know the dimensionality of the action and state vectors.
# Here we inspect info.json to determine what those dimensions represent.
# We do not assume the meaning of individual dimensions unless the
# dataset metadata provides that information.

# %%

print("\n" + "=" * 60)
print("ACTION METADATA")
print("=" * 60)

action_info = info.get("features", {}).get("action")

if action_info is not None:
    print(json.dumps(action_info, indent=2))
else:
    print("No action metadata found.")


print("\n" + "=" * 60)
print("OBSERVATION.STATE METADATA")
print("=" * 60)

state_info = info.get("features", {}).get("observation.state")

if state_info is not None:
    print(json.dumps(state_info, indent=2))
else:
    print("No observation.state metadata found.")

# %%
# Inspect all metadata files available in the HYDRA dataset

metadata_files = [
    f for f in all_files
    if f.startswith("meta/")
]

for f in metadata_files:
    print(f)
# Test: display several frames from one episode
# This helps us determine how the robot arm moves in the main camera.

episode_id = 0
camera_key = "observation.images.image"

filename, from_ts, to_ts = resolve_episode_video(episode_id, camera_key)

video_path = hf_hub_download(
    repo_id=DATASET_REPO,
    repo_type="dataset",
    filename=filename
)

cap = cv2.VideoCapture(video_path)

# Pick several times throughout the episode
times = np.linspace(from_ts, to_ts, 5)

plt.figure(figsize=(15, 8))

for i, t in enumerate(times):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()

    if ok:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        plt.subplot(2, 3, i + 1)
        plt.imshow(frame_rgb)
        plt.title(f"t = {t - from_ts:.1f}s")
        plt.axis("off")

cap.release()

plt.tight_layout()
plt.show()
#%%
# print("x =", x)
# print("y =", y)
# print("box_w =", box_w)
# print("box_h =", box_h)


#%%
x = 181
y = 88
box_w = 41
box_h = 31
episode_id = 0
camera_key = "observation.images.image"

filename, from_ts, to_ts = resolve_episode_video(
    episode_id,
    camera_key
)

video_path = hf_hub_download(
    repo_id=DATASET_REPO,
    repo_type="dataset",
    filename=filename
)

cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_MSEC, from_ts * 1000)

ok, frame = cap.read()
cap.release()

if ok:
    preview = frame.copy()

    cv2.rectangle(
        preview,
        (x, y),
        (x + box_w, y + box_h),
        (0, 255, 0),
        2
    )

    preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 7))
    plt.imshow(preview_rgb)
    plt.title("Episode 0 — Gripper Box Check")
    plt.axis("off")
    plt.show()
else:
    print("Could not read frame.")








# %%
# Track the gripper using fast optical flow
# Use your tuned green-box location
x = 181
y = 88
box_w = 41
box_h = 31
    
episode_id = 0
camera_key = "observation.images.image"

filename, from_ts, to_ts = resolve_episode_video(
    episode_id,
    camera_key
)

video_path = hf_hub_download(
    repo_id=DATASET_REPO,
    repo_type="dataset",
    filename=filename
)

cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_MSEC, from_ts * 1000)

ok, first_frame = cap.read()

if not ok:
    print("Could not read the first frame.")

else:


    old_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)

    # Find trackable points inside the gripper box
    mask = np.zeros_like(old_gray)
    mask[y:y + box_h, x:x + box_w] = 255

    points = cv2.goodFeaturesToTrack(
        old_gray,
        mask=mask,
        maxCorners=20,
        qualityLevel=0.01,
        minDistance=5
    )

    trajectory = []

    if points is None:
        print("Could not find trackable points inside the gripper box.")

    else:
        # Start trajectory at the center of the box
        trajectory.append(
            (x + box_w // 2, y + box_h // 2)
        )

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Track the points into the new frame
            new_points, status, error = cv2.calcOpticalFlowPyrLK(
                old_gray,
                gray,
                points,
                None
            )

            if new_points is None:
                break

            # Keep points that were successfully tracked
            good_new = new_points[status == 1]

            if len(good_new) == 0:
                break

            # Average position of the tracked gripper features
            center = np.mean(good_new, axis=0)

            point_x = int(center[0])
            point_y = int(center[1])

            trajectory.append((point_x, point_y))

            # Prepare for the next frame
            old_gray = gray
            points = good_new.reshape(-1, 1, 2)

        cap.release()

        # Draw trajectory on the first frame
        output = first_frame.copy()

        for i in range(1, len(trajectory)):
            cv2.line(
                output,
                trajectory[i - 1],
                trajectory[i],
                (0, 0, 255),
                2
            )

        # Display result
        output_rgb = cv2.cvtColor(
            output,
            cv2.COLOR_BGR2RGB
        )

        plt.figure(figsize=(10, 7))
        plt.imshow(output_rgb)
        plt.title(
            f"Episode {episode_id} — Gripper Trajectory"
        )
        plt.axis("off")
        plt.show()

        # Save image
        output_path = (
            OUT_DIR /
            f"gripper_trajectory_episode_{episode_id}.png"
        )

        cv2.imwrite(
            str(output_path),
            output
        )

        print(
            "Trajectory points:",
            len(trajectory)
        )

        print(
            "Saved:",
            output_path
        )
        
#%%
# ============================================================
# 1. TASK DISTRIBUTION
# ============================================================

# Number of episodes for each task

task_counts = df.groupby("task_index")["episode_index"].nunique()

task_names = {
    0: "Make coffee",
    1: "Place dishes",
    2: "Make toast"
}

labels = [
    task_names[i]
    for i in task_counts.index
]

plt.figure(figsize=(8, 5))

plt.bar(labels, task_counts.values)

plt.title("Number of Episodes by Task")
plt.xlabel("Task")
plt.ylabel("Number of Episodes")

plt.xticks(rotation=15)

plt.savefig(
    OUT_DIR / "task_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 2. EPISODE LENGTH DISTRIBUTION
# ============================================================

# Distribution of episode lengths

episode_lengths = df.groupby("episode_index").size()

plt.figure(figsize=(8, 5))

plt.hist(episode_lengths, bins=30)

plt.title("Distribution of Episode Lengths")
plt.xlabel("Frames per Episode")
plt.ylabel("Number of Episodes")

plt.savefig(
    OUT_DIR / "episode_length_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

#%%
# Plot action dimensions 0, 1, and 2 over time for one demonstration
episode = df[df["episode_index"] == df["episode_index"].iloc[0]].copy()

# Convert the action vectors into separate columns
episode_actions = np.stack(episode["action"].to_numpy())

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

for i in range(3):
    axes[i].plot(episode["frame_index"], episode_actions[:, i])
    axes[i].set_ylabel(f"Action {i}")
    axes[i].set_title(f"Action Dimension {i} Over Time")
    axes[i].grid(True)

axes[2].set_xlabel("Frame")

plt.tight_layout()
plt.savefig(OUT_DIR / "action_over_time.png")
plt.close()

# ============================================================
# 4. ACTION DIMENSION 0 DISTRIBUTION
# ============================================================

# Distribution of action dimension 0

actions = np.stack(df["action"].to_numpy())

plt.figure(figsize=(10, 5))

plt.hist(actions[:, 0], bins=50)

plt.title("Distribution of Action Dimension 0")
plt.xlabel("Action Value")
plt.ylabel("Frequency")

plt.savefig(
    OUT_DIR / "action_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 5. JOINT DISTRIBUTION OF ACTION DIMENSIONS 0 AND 1
# ============================================================

# Joint distribution of action dimensions 0 and 1

actions = np.stack(df["action"].to_numpy())

plt.figure(figsize=(7, 6))

plt.scatter(
    actions[:, 0],
    actions[:, 1],
    s=2,
    alpha=0.2
)

plt.xlabel("Action Dimension 0")
plt.ylabel("Action Dimension 1")
plt.title("Joint Distribution of Action Dimensions 0 and 1")

plt.savefig(
    OUT_DIR / "action_joint_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 6. SEVEN ACTION DIMENSIONS BOXPLOT
# ============================================================

# Distribution of all action dimensions

actions = np.stack(df["action"].to_numpy())

plt.figure(figsize=(10, 6))

plt.boxplot(actions)

plt.title("Distribution of Action Dimensions")
plt.xlabel("Action Dimension")
plt.ylabel("Action Value")

plt.savefig(
    OUT_DIR / "action_dimensions_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 7. ROBOTICS-SPECIFIC METRICS
# ============================================================

# Calculate robotics-specific metrics for each task
task_metrics = []

for task_id, task_df in df.groupby("task_index"):
    episode_vecs = [
        np.stack(ep_df["action"].to_numpy())
        for _, ep_df in task_df.groupby("episode_index")
    ]

    # Calculate metrics for each episode
    episode_metric_values = []

    for vecs in episode_vecs:
        episode_metric_values.append({
            "temporal_smoothness": temporal_smoothness(vecs),
            "action_diversity": action_diversity(vecs)
        })

    # Average the episode-level metrics
    temporal_avg = np.mean([
        x["temporal_smoothness"] for x in episode_metric_values
    ])

    diversity_avg = np.mean([
        x["action_diversity"] for x in episode_metric_values
    ])

    redundancy = trajectory_redundancy(episode_vecs)

    task_metrics.append({
        "task_index": task_id,
        "temporal_smoothness": temporal_avg,
        "action_diversity": diversity_avg,
        "trajectory_redundancy": redundancy
    })

task_metrics_df = pd.DataFrame(task_metrics)

# Get task names

task_metrics_df["task"] = task_metrics_df["task_index"].map(task_names)

# Create three subplots
fig, axes = plt.subplots(3, 1, figsize=(10, 12))

metrics = [
    ("temporal_smoothness", "Temporal Smoothness"),
    ("action_diversity", "Action Diversity"),
    ("trajectory_redundancy", "Trajectory Redundancy")
]

for ax, (column, title) in zip(axes, metrics):
    ax.bar(task_metrics_df["task"], task_metrics_df[column])
    ax.set_title(title)
    ax.set_ylabel("Value")
    ax.tick_params(axis="x", rotation=20)

axes[2].set_xlabel("Task")

plt.tight_layout()
plt.savefig(OUT_DIR / "robotics_metrics_by_task.png")
plt.close()

print(task_metrics_df)
