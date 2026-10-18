"""On-demand aligned camera, proprioception, and target samples for HYDRA."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data import hydra_schema


CAMERAS = ("observation.images.image", "observation.images.wrist_image")


class HydraVisionDataset(Dataset):
    """Return synchronized (main image, wrist image, robot state, target).

    Frames are decoded on demand. This avoids retaining the hundreds of
    thousands of full-resolution frames in memory. `image_size` is (height,
    width); output images are float32 RGB tensors in [0, 1], shaped (3, H, W).
    """

    def __init__(self, dataset_path, episodes, image_size=(96, 128)):
        self.dataset_path = Path(dataset_path)
        self.image_size = tuple(image_size)
        self.cache_dir = (
            self.dataset_path.parent.parent / "processed" / "vision_frame_cache"
            / self.dataset_path.name / f"{self.image_size[0]}x{self.image_size[1]}"
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_arrays: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._episodes = {}
        self._samples = []
        self._lookup = {}

        metadata_files = sorted((self.dataset_path / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        if not metadata_files:
            raise FileNotFoundError(f"No episode metadata found under {self.dataset_path / 'meta' / 'episodes'}")
        metadata = pd.concat([pd.read_parquet(path) for path in metadata_files], ignore_index=True)
        metadata = metadata.set_index("episode_index", drop=False)

        for episode in episodes:
            episode_id = int(episode["episode_id"])
            if episode_id not in metadata.index:
                raise KeyError(f"Episode {episode_id} is missing from video metadata")
            row = metadata.loc[episode_id]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            state = np.asarray(episode["state"], dtype=np.float32)
            action = np.asarray(episode["action"], dtype=np.float32)
            timestamps = np.asarray(episode["timestamp"], dtype=np.float64)
            n = min(len(state), len(action), len(timestamps)) - 1
            if n <= 0:
                continue
            self._episodes[episode_id] = {
                "state": state,
                "action": action,
                "timestamps": timestamps,
                "video": {
                    camera: {
                        "file_index": int(row[f"videos/{camera}/file_index"]),
                        "chunk_index": int(row[f"videos/{camera}/chunk_index"]),
                        "from_timestamp": float(row[f"videos/{camera}/from_timestamp"]),
                    }
                    for camera in CAMERAS
                },
                "n": n,
            }
            self._samples.extend((episode_id, step) for step in range(n))
            self._lookup[episode_id] = {step: len(self._samples) - n + step for step in range(n)}
            self._ensure_episode_cache(episode_id)

        if not self._samples:
            raise ValueError("No usable transitions in the selected episodes")

    def __len__(self):
        return len(self._samples)

    @property
    def observations(self) -> np.ndarray:
        return np.stack([
            hydra_schema.policy_observation(self._episodes[eid]["state"][step])
            for eid, step in self._samples
        ]).astype(np.float32)

    @property
    def targets(self) -> np.ndarray:
        return np.stack([
            hydra_schema.make_target(
                self._episodes[eid]["state"][step],
                self._episodes[eid]["state"][step + 1],
                self._episodes[eid]["action"][step],
            )
            for eid, step in self._samples
        ]).astype(np.float32)

    def _cache_path(self, episode_id: int, camera: str) -> Path:
        camera_name = "main" if camera == CAMERAS[0] else "wrist"
        return self.cache_dir / f"episode-{episode_id:06d}-{camera_name}.npy"

    def _cached_camera(self, episode_id: int, camera: str, n: int) -> np.ndarray | None:
        path = self._cache_path(episode_id, camera)
        if not path.exists():
            return None
        try:
            frames = np.load(path, mmap_mode="r")
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            return None
        expected = (n, self.image_size[0], self.image_size[1], 3)
        if frames.shape != expected or frames.dtype != np.uint8:
            del frames
            path.unlink(missing_ok=True)
            return None
        return frames

    def _decode_episode(self, episode_id: int, camera: str) -> np.ndarray:
        episode = self._episodes[episode_id]
        video = episode["video"][camera]
        path = (self.dataset_path / "videos" / camera /
                f"chunk-{video['chunk_index']:03d}" / f"file-{video['file_index']:03d}.mp4")
        height, width = self.image_size
        n = episode["n"]
        cache_path = self._cache_path(episode_id, camera)
        temporary_path = cache_path.with_name(cache_path.stem + ".partial.npy")
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera video: {path}")
        start_time = video["from_timestamp"] + float(episode["timestamps"][0])
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0.0

        # Some HYDRA episode metadata marks an episode at the exact duration
        # of the preceding MP4, even though its frames start in the next file.
        # Advance one file and carry the time offset across that boundary.
        start_frame = int(round(start_time * fps)) if fps > 0 else 0
        if fps > 0 and start_frame + n > frame_count and start_time >= duration - 0.2:
            next_file = path.with_name(f"file-{video['file_index'] + 1:03d}.mp4")
            if next_file.is_file():
                capture.release()
                capture = cv2.VideoCapture(str(next_file))
                if not capture.isOpened():
                    raise RuntimeError(f"Could not open adjacent camera video: {next_file}")
                start_time = max(0.0, start_time - duration)
                path = next_file

        if not capture.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000.0):
            capture.release()
            raise RuntimeError(f"Could not seek {camera} to {start_time:.3f}s in {path}")
        frames = np.lib.format.open_memmap(
            temporary_path, mode="w+", dtype=np.uint8,
            shape=(n, height, width, 3),
        )
        try:
            for step in range(n):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"Could not decode {camera} frame {step} for episode {episode_id}"
                    )
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                frames[step] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.flush()
        except Exception:
            del frames
            temporary_path.unlink(missing_ok=True)
            raise
        finally:
            capture.release()
        del frames
        temporary_path.replace(cache_path)
        return np.load(cache_path, mmap_mode="r")

    def _ensure_episode_cache(self, episode_id: int) -> None:
        episode = self._episodes[episode_id]
        for camera in CAMERAS:
            if self._cached_camera(episode_id, camera, episode["n"]) is None:
                print(f"  caching episode {episode_id} {camera.rsplit('.', 1)[-1]} frames", flush=True)
                self._decode_episode(episode_id, camera)

    def _episode_images(self, episode_id: int) -> tuple[np.ndarray, np.ndarray]:
        arrays = self._cache_arrays.pop(episode_id, None)
        if arrays is None:
            episode = self._episodes[episode_id]
            arrays = tuple(
                self._cached_camera(episode_id, camera, episode["n"])
                for camera in CAMERAS
            )
            if any(array is None for array in arrays):
                raise RuntimeError(f"Frame cache is incomplete for episode {episode_id}")
        self._cache_arrays[episode_id] = arrays
        while len(self._cache_arrays) > 8:
            self._cache_arrays.popitem(last=False)
        return arrays

    def _read_image(self, episode_id: int, step: int, camera_index: int) -> np.ndarray:
        images = self._episode_images(episode_id)[camera_index][step]
        return np.ascontiguousarray(images.transpose(2, 0, 1), dtype=np.float32) / 255.0

    def __getitem__(self, index):
        episode_id, step = self._samples[index]
        main, wrist = self.get_images(episode_id, step)
        state = hydra_schema.policy_observation(self._episodes[episode_id]["state"][step])
        target = hydra_schema.make_target(
            self._episodes[episode_id]["state"][step],
            self._episodes[episode_id]["state"][step + 1],
            self._episodes[episode_id]["action"][step],
        )
        return (
            torch.from_numpy(main), torch.from_numpy(wrist),
            torch.as_tensor(state, dtype=torch.float32),
            torch.as_tensor(target, dtype=torch.float32),
        )

    def get_images(self, episode_id: int, step: int):
        """Get a pair of aligned CHW float RGB frames for rollout."""
        if episode_id not in self._lookup or step not in self._lookup[episode_id]:
            raise IndexError(f"No visual sample for episode {episode_id}, step {step}")
        return (
            self._read_image(episode_id, step, 0),
            self._read_image(episode_id, step, 1),
        )

    def close(self):
        self._cache_arrays.clear()

    def __del__(self):
        self.close()
