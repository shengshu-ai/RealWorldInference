"""Episode video recording for simulator workers."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np

from utils.message import Observation


class EpisodeRecorder:
    """Collect one frame per executed action and save one MP4 per episode."""

    def __init__(self, enabled: bool = False, fps: int = 30, max_frames: Optional[int] = None):
        self.enabled = enabled
        self.fps = fps
        self.max_frames = max_frames
        self._frames: List[np.ndarray] = []

    def reset(self) -> None:
        self._frames.clear()

    def add_obs(self, obs: Optional[Observation]) -> None:
        if not self.enabled or obs is None or not obs.images:
            return
        if self.max_frames is not None and len(self._frames) >= self.max_frames:
            return
        self._frames.append(compose_views(obs.images))

    def save(self, path: str) -> None:
        if not self.enabled or not self._frames:
            return
        import cv2

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        h, w = self._frames[0].shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        try:
            for frame in self._frames:
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()


def compose_views(images: Dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate the latest frame of every view horizontally at a common height."""
    frames = []
    for image in images.values():
        arr = np.asarray(image, dtype=np.uint8)
        frames.append(arr[-1] if arr.ndim == 4 else arr)
    if len(frames) == 1:
        return frames[0]
    target_h = min(f.shape[0] for f in frames)
    if any(f.shape[0] != target_h for f in frames):
        import cv2

        frames = [
            cv2.resize(f, (max(1, int(f.shape[1] * target_h / f.shape[0])), target_h))
            for f in frames
        ]
    return np.concatenate(frames, axis=1)


def episode_video_path(output_dir: str, task: str, episode: int, success: bool) -> str:
    safe_task = task.replace("/", "__")
    name = f"{safe_task}_ep{episode:02d}_{'ok' if success else 'fail'}.mp4"
    return os.path.join(output_dir, "exec_videos", name)
