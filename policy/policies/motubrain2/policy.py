"""Adapt RWI observations to the public Motubrain 2.0 RawPolicy.

The embodiment (cameras, state and action sizes, prompt, camera transform and
observation history) comes from the ``rwi`` section of a Motubrain profile; see
``policy/policies/motubrain2/profile.py``. ``policy/profiles/astribot_pt3.json``
describes the Astribot S1, ``policy/profiles/robocasa365.json`` the
RoboCasa365 simulator and ``policy/profiles/robotwin.json`` RoboTwin 2.0.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np
import torch

from motubrain2.inference.rtc import TrainRTC
from policy.policies import BasePolicy
from utils.message import Action, Observation, WireConfig

from .profile import BUNDLED_PROFILES, DEFAULT_PROFILE, AdapterConfig, ProfileSource, adapter_config

if TYPE_CHECKING:  # only for annotations; importing it needs the full checkpoint stack
    from motubrain2.inference.policy import RawPolicy


_ANCHOR_FORMAT = "anchor_then_future_v1"
_TIMESTAMP_TOLERANCE = 1e-6


def _camera_clip(image: np.ndarray) -> torch.Tensor:
    clip = np.asarray(image)
    if clip.ndim == 3:
        clip = clip[None]
    if (
        clip.ndim != 4
        or clip.shape[0] != 1
        or clip.shape[-1] != 3
        or min(clip.shape) == 0
        or clip.dtype != np.uint8
    ):
        raise ValueError("Each camera must provide one uint8 RGB frame")
    if not clip.flags.c_contiguous or not clip.flags.writeable:
        clip = clip.copy(order="C")
    return torch.from_numpy(clip)


def _frames(image: np.ndarray) -> np.ndarray:
    """Return one view's frames as a C-contiguous uint8 array shaped [T, H, W, 3]."""
    clip = np.asarray(image)
    if clip.ndim == 3:
        clip = clip[None]
    if clip.ndim != 4 or clip.shape[-1] != 3 or min(clip.shape) == 0 or clip.dtype != np.uint8:
        raise ValueError("Each camera must provide uint8 RGB frames shaped [T, H, W, 3]")
    return np.ascontiguousarray(clip)


class _SparseEpisodeFrames:
    """Episode frame timeline for Motubrain sparse history.

    Frame 0 is the first observation of the episode; later frames are the ones
    the WireConfig stores (one every ``video_action_rate`` executed steps). Only
    frame 0 and the most recent frames that ``SparseHistory.indices`` can select
    are kept.
    """

    def __init__(self, sparse_history, cameras):
        self._sparse = sparse_history
        self._cameras = tuple(cameras)
        span = (sparse_history.rgb_frames - 1) * sparse_history.frame_stride + 1
        self._first: Dict[str, np.ndarray] = {}
        self._recent: Dict[str, deque] = {name: deque(maxlen=span) for name in self._cameras}
        self._count = 0

    def reset(self) -> None:
        self._first.clear()
        for frames in self._recent.values():
            frames.clear()
        self._count = 0

    def extend(self, images) -> None:
        clips = {name: _frames(images[name]) for name in self._cameras}
        counts = {len(clip) for clip in clips.values()}
        if len(counts) != 1:
            raise ValueError("Sparse history needs the same number of new frames for every camera")
        for name, clip in clips.items():
            known = self._first.get(name)
            if known is not None and known.shape != clip.shape[1:]:
                raise ValueError(f"Camera {name} changed resolution within an episode")
            for frame in clip:
                if name not in self._first:
                    self._first[name] = frame
                self._recent[name].append(frame)
        self._count += counts.pop()

    def _frame(self, name: str, index: int) -> np.ndarray:
        if index == 0:
            return self._first[name]
        recent = self._recent[name]
        offset = index - (self._count - len(recent))
        if not 0 <= offset < len(recent):
            raise RuntimeError(f"sparse history frame {index} is no longer buffered")
        return recent[offset]

    def request(self):
        """Return (current cameras, history cameras) for Motubrain's raw encoder."""
        if self._count == 0:
            raise ValueError("Sparse history needs at least one frame")
        current = self._count - 1
        indices = self._sparse.indices(current)
        cameras, history = {}, {}
        for name in self._cameras:
            cameras[name] = torch.from_numpy(self._frame(name, current)[None].copy())
            history[name] = torch.from_numpy(
                np.stack([self._frame(name, i) for i in indices])
            )
        return cameras, history


def _validate_anchor_timing(metadata: dict, plan_timestamp: float | None) -> None:
    try:
        anchor = float(metadata["rtc_anchor_timestamp"])
        constraint = float(metadata["action_constraint_timestamp"])
        future = float(metadata["rtc_future_timestamp"])
        interval = float(metadata["rtc_plan_dt"])
        plan = float(plan_timestamp)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("RTC anchor requires consecutive plan timestamps") from exc
    if (
        not all(math.isfinite(t) for t in (anchor, constraint, future, interval, plan))
        or interval <= 0
        or abs(constraint - anchor) > _TIMESTAMP_TOLERANCE
        or abs(future - anchor - interval) > _TIMESTAMP_TOLERANCE
        or abs(plan - future) > _TIMESTAMP_TOLERANCE
    ):
        raise ValueError("RTC anchor must precede the observation plan by one interval")


def _train_rtc(observation: Observation, action_dim: int) -> TrainRTC | None:
    metadata = observation.kwargs or {}
    delay = metadata.get("rtc_d", 0)
    if (
        isinstance(delay, (bool, np.bool_))
        or not isinstance(delay, (int, np.integer))
        or delay < 0
    ):
        raise ValueError("rtc_d must be a nonnegative integer")

    wire_format = metadata.get("rtc_constraint_format")
    anchor_count = metadata.get("rtc_anchor_count", 0)
    if type(anchor_count) is not int or (
        (wire_format is None and anchor_count != 0)
        or (wire_format is not None and (wire_format != _ANCHOR_FORMAT or anchor_count != 1))
    ):
        raise ValueError("Expected anchor_then_future_v1 with one RTC anchor")
    if wire_format is None and any(
        name in metadata
        for name in ("rtc_anchor_timestamp", "rtc_future_timestamp", "rtc_plan_dt")
    ):
        raise ValueError("RTC anchor timestamps require anchor_then_future_v1")

    if observation.action_constraint is None:
        if wire_format is not None:
            raise ValueError("RTC anchor requires an action constraint")
        return None
    rows = np.asarray(observation.action_constraint, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != action_dim or not np.isfinite(rows).all():
        raise ValueError(f"RTC constraints must be finite [N, {action_dim}] actions")
    if wire_format is not None:
        if len(rows) < 2:
            raise ValueError("RTC constraints require an anchor and a future action")
        _validate_anchor_timing(metadata, observation.timestamp)
        return TrainRTC(anchor=rows[0], future=rows[1:], delay=int(delay))
    if len(rows):
        return TrainRTC(anchor=None, future=rows, delay=int(delay))
    return None


class Motubrain2Policy(BasePolicy):
    """Bridge an RWI observation/action contract to a Motubrain RawPolicy.

    ``profile`` is the profile JSON passed to Motubrain 2.0 (path or parsed
    dict); its ``rwi`` section selects the embodiment. It defaults to the
    bundled Astribot S1 profile. ``calibration_path`` overrides the bundled
    Astribot S1 head-camera mount calibration.
    """

    def __init__(
        self,
        *,
        raw_policy: "RawPolicy",
        profile: ProfileSource = DEFAULT_PROFILE,
        calibration_path: Optional[str | Path] = None,
    ):
        config = adapter_config(profile)
        processor = raw_policy.processor
        if (processor.actions.wire_dim != config.action_dim
                or processor.action_steps != config.action_steps):
            raise ValueError(
                f"Profile expects {config.action_steps} actions of {config.action_dim} "
                f"values, but the checkpoint produces {processor.action_steps} of "
                f"{processor.actions.wire_dim}"
            )
        if config.history == "single" and (
            processor.observed_frames != 1 or processor.sparse_history is not None
        ):
            raise ValueError("Profile history 'single' requires a single-frame checkpoint")
        if config.history == "sparse" and processor.sparse_history is None:
            raise ValueError("Profile history 'sparse' requires Motubrain sparse_history")
        self._config = config
        self._episode = (
            _SparseEpisodeFrames(processor.sparse_history, config.cameras)
            if config.history == "sparse" else None
        )
        self._raw_policy = raw_policy
        self._camera_provider = None
        if config.camera_extrinsic == "astribot_head":
            # Imported here so profiles without Astribot extrinsics do not need scipy.
            from .astribot_camera import AstribotHeadCameraExtrinsicProvider

            if calibration_path is None:
                calibration_path = BUNDLED_PROFILES / "astribot_s1_head_rgbd.json"
            self._camera_provider = AstribotHeadCameraExtrinsicProvider(calibration_path)
        self._instruction = None
        self._observation = None

    @property
    def config(self) -> AdapterConfig:
        return self._config

    def reset(self) -> None:
        self._raw_policy.reset()
        if self._episode is not None:
            self._episode.reset()
        self._instruction = None
        self._observation = None

    def set_instruction(self, instruction: str) -> None:
        self._instruction = instruction

    def update_obs(self, observation: Observation) -> None:
        self._observation = observation

    def get_wire_config(self) -> WireConfig:
        return WireConfig.from_dict(self._config.wire_config.to_dict())

    def _camera_extrinsic(self, observation: Observation) -> Optional[np.ndarray]:
        source = self._config.camera_extrinsic
        if source == "none":
            return None
        camera = (observation.kwargs or {}).get("camera_extrinsic")
        if camera is None:
            if source == "observation":
                raise ValueError("This profile requires observation.kwargs['camera_extrinsic']")
            if observation.joint_state is None:
                raise ValueError("Camera extrinsics require Astribot joint_state")
            camera = self._camera_provider(observation.joint_state)
        camera = np.asarray(camera, dtype=np.float64)
        if camera.shape != (4, 4) or not np.isfinite(camera).all():
            raise ValueError("Expected a finite 4x4 camera-to-base transform")
        return camera

    def get_action(self) -> Action:
        config = self._config
        observation = self._observation
        if observation is None:
            raise RuntimeError("Motubrain inference requires an observation")
        state = np.asarray(observation.state, dtype=np.float64)
        if state.shape != (config.state_dim,) or not np.isfinite(state).all():
            raise ValueError(f"Motubrain inference requires a finite {config.state_dim}-D state")
        camera = self._camera_extrinsic(observation)
        missing = [name for name in config.cameras if name not in observation.images]
        if missing:
            raise ValueError(f"Missing camera views: {', '.join(missing)}")

        instruction = observation.instruction
        if instruction is None:
            instruction = self._instruction
        payload = {"instruction": config.prompt(instruction)}
        if self._episode is None:
            payload["cameras"] = {
                name: _camera_clip(observation.images[name])
                for name in config.cameras
            }
        else:
            # The WireConfig sends every frame stored since the previous request.
            self._episode.extend(observation.images)
            payload["cameras"], payload["history_cameras"] = self._episode.request()
        if config.state_reference:
            # Reference pose for relative action fields; Motubrain requires [action_dim].
            payload["state"] = state
        if camera is not None:
            payload["camera_extrinsic"] = camera
        result = self._raw_policy.predict(payload, rtc=_train_rtc(observation, config.action_dim))
        action = result["decoded_action"].detach().cpu().float().numpy()
        valid = result["decoded_valid"]
        expected = (config.action_steps, config.action_dim)
        if (
            action.shape != expected
            or not np.isfinite(action).all()
            or valid.shape != action.shape
            or valid.dtype != torch.bool
            or not valid.all().item()
        ):
            raise ValueError(
                f"Expected a fully valid, finite {expected[0]} x {expected[1]} action chunk"
            )
        return Action(action=action, timestamp=observation.timestamp)
