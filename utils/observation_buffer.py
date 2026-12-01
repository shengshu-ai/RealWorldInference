"""Shared observation image history and wire-format preparation."""

# Libero still uses Python 3.8; keep annotations lazy when importing this module.
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from utils.message import Observation, WireConfig
from utils.logging_utils import setup_logger

logger = setup_logger("Executor")


class ObservationBuffer:
    """Time-stacked observation image buffer owned by the executor.

    The buffer stores each view as a single numpy array:
    ``Dict[str, np.ndarray]`` where values are shaped ``[T, H, W, C]``.
    """

    def __init__(
        self,
        video_length: int = 1,
        video_action_rate: int = 1,
        image_format: str = "jpeg",
        jpeg_quality: int = 95,
    ):
        self.video_length = int(video_length)
        self.video_action_rate = max(1, int(video_action_rate))
        self.image_format = image_format
        self.jpeg_quality = int(jpeg_quality)
        self.images: Dict[str, np.ndarray] = {}
        self._action_steps = 0

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        wire_config: Optional[WireConfig] = None,
    ) -> "ObservationBuffer":
        obs_cfg = config.get("observation", {}) or {}
        wire = wire_config
        video_length = obs_cfg.get("video_length", getattr(wire, "video_length", 1))
        video_action_rate = obs_cfg.get("video_action_rate", getattr(wire, "video_action_rate", 1))
        image_format = obs_cfg.get("image_format", getattr(wire, "image_format", "jpeg"))
        jpeg_quality = obs_cfg.get("jpeg_quality", getattr(wire, "jpeg_quality", 95))
        return cls(
            video_length=video_length,
            video_action_rate=video_action_rate,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
        )

    def reset(self):
        self.images.clear()
        self._action_steps = 0

    def configure(self, wire_config: WireConfig) -> None:
        """Replace buffer parameters from an authoritative WireConfig.

        Unlike ``from_config``, this ignores ``observation`` dict overrides so
        a session-level handshake (e.g. CMD_START) can fully replace defaults.
        """
        self.video_length = int(wire_config.video_length)
        self.video_action_rate = max(1, int(wire_config.video_action_rate))
        self.image_format = wire_config.image_format
        self.jpeg_quality = int(wire_config.jpeg_quality)
        self.reset()

    @property
    def enabled(self) -> bool:
        return self.video_length != 1

    def seed(self, obs: Observation):
        """Prime the buffer with the first observation of a session."""
        if self.images or not obs.images:
            return
        self._append_images(obs.images)

    def should_capture_after_action(self) -> bool:
        """Advance the waypoint counter; return True if a frame should be stored.

        Call once per consumed waypoint. When this returns False, callers can
        skip ``controller.get_observation()`` unless another hook needs it.
        """
        self._action_steps += 1
        return self._action_steps % self.video_action_rate == 0

    def newest_frame_lag(self) -> int:
        """Return how many executed steps the newest history frame trails the current step.

        Read-only. Frames are stored every ``video_action_rate`` steps, so the
        newest stored frame is ``steps % video_action_rate`` steps old. An empty
        history reports 0 because the next ``seed`` stores the current frame.
        """
        if not self.images:
            return 0
        return self._action_steps % self.video_action_rate

    def record_after_action(self, obs: Observation) -> None:
        """Append ``obs.images`` after a positive ``should_capture_after_action``."""
        if obs.images:
            self._append_images(obs.images)

    def update_after_action(self, obs: Observation):
        """Record one post-action observation, respecting ``video_action_rate``.

        Prefer ``should_capture_after_action`` + ``record_after_action`` when
        the caller wants to avoid ``get_observation`` on skipped steps.
        """
        if not self.should_capture_after_action():
            return
        self.record_after_action(obs)

    def to_images(self) -> Dict[str, np.ndarray]:
        if self.video_length == -1:
            images = self._format_images(self.images)
            self.images = {}
            return images
        return self._format_images(self.images)

    def prepare_current_images(self, images: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Normalize current camera views to time-batched wire arrays."""
        return {name: self._as_time_batch(image) for name, image in images.items()}

    def _append_images(self, images: Dict[str, np.ndarray]):
        for name, image in images.items():
            batch = self._as_time_batch(image)
            if name in self.images:
                self.images[name] = np.concatenate([self.images[name], batch], axis=0)
            else:
                self.images[name] = batch.copy()

            if self.video_length > 0 and self.images[name].shape[0] > self.video_length:
                self.images[name] = self.images[name][-self.video_length:]

    @staticmethod
    def _as_time_batch(image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image)
        if arr.ndim == 3:
            return arr[np.newaxis, ...]
        if arr.ndim >= 4:
            return arr
        logger.error(f"Image array has unexpected dimensions: {arr.shape}")
        return arr.reshape((1,) + arr.shape)

    @staticmethod
    def _format_images(images: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        formatted: Dict[str, np.ndarray] = {}
        for name, batch in images.items():
            formatted[name] = batch
        return formatted
