"""
AsyncExecutor — timestamp-aligned action buffer with pluggable inference trigger.

A background publish thread sends actions to the robot at ``publish_rate``
(default 50Hz). Action chunks arrive at ``chunk_rate`` (default 10Hz), are merged
into a timestamped plan buffer, and are interpolated on the fly to fill the dense
publish stream. When a new chunk arrives, its first timestamp is aligned to the
nearest buffer timestamp by binary search; overlap is blended and tail frames are
appended.

Modes (action.async_mode):
    - "sync":  trigger inference when plan-frame buffer AND dense buffer empty
    - "async": trigger inference when remaining plan frames < async_min_remaining
    - "rtc":   same trigger as async, plus attach action_constraint and rtc_d

Wire protocol assumption:
    ``Action.timestamp`` = chunk start time t0;
    frame i timestamp    = t0 + i / chunk_rate.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Dict, Optional

import numpy as np

from slave.executors import diagnostics, filters, plan_buffer
from utils.message import Action, Observation, WireConfig
from utils.observation_buffer import ObservationBuffer
from utils.logging_utils import setup_logger
import utils.interpolation as interpolation
logger = setup_logger("AsyncExecutor")

lifecycle_logger = setup_logger("Executor")


def _parse_segments(raw_segments) -> list[tuple[int, int]]:
    if raw_segments is None:
        return []
    segments = []
    for item in raw_segments:
        if isinstance(item, dict):
            start, length = item["start"], item.get("length", 4)
        elif len(item) == 3 and isinstance(item[0], str):
            _, start, end = item
            length = int(end) - int(start)
        else:
            start, length = item
        segments.append((int(start), int(length)))
    return segments


def _parse_indices(raw_indices) -> list[int]:
    if raw_indices is None:
        return []
    return [int(i) for i in raw_indices]


def _require_layout_value(layout_cfg: Dict[str, Any], key: str):
    if key not in layout_cfg:
        raise ValueError(
            f"AsyncExecutor requires controller.layout.{key}. "
            "Use configs/robots/*.py so the robot profile injects layout metadata."
        )
    return layout_cfg[key]


def _default_interpolation_class(action_type: str, quat_segments: list[tuple[int, int]]) -> str:
    if quat_segments:
        return "EefInterpolation"
    if action_type.startswith("eef"):
        return "PolynomialInterpolation"
    return "TimeBasedInterpolation"


class AsyncExecutor:
    """50Hz publish thread + timestamp-aligned chunk replacement."""

    def __init__(self, config: Dict[str, Any], robot: Any, wire_config: Optional[WireConfig] = None):
        self.config = config
        self.robot = robot
        self._running = True
        self._paused = False
        self.last_commanded_action: Optional[np.ndarray] = None
        action_cfg = config.get("action", {}) or {}
        robot_cfg = config.get("controller", {}) or {}
        layout_cfg = robot_cfg.get("layout", {}) or {}

        self.action_type = str(
            action_cfg.get(
                "action_type",
                action_cfg.get("representation", robot_cfg.get("action_type", "eef")),
            )
        ).lower()
        self.action_dim = int(_require_layout_value(layout_cfg, "dim"))
        self.quat_segments = _parse_segments(_require_layout_value(layout_cfg, "quat_segments"))
        self.gripper_indices = _parse_indices(layout_cfg.get("gripper_indices"))
        self.no_filter_indices = _parse_indices(_require_layout_value(layout_cfg, "no_filter_indices"))
        self.xyz_segments = _parse_segments(_require_layout_value(layout_cfg, "xyz_segments"))
        jump_cfg = action_cfg.get("jump_detection", {}) or {}
        self.layout_jump_threshold = float(_require_layout_value(layout_cfg, "jump_threshold"))
        raw_jump_threshold = jump_cfg.get("threshold")
        self.jump_threshold = float(
            self.layout_jump_threshold if raw_jump_threshold is None else raw_jump_threshold
        )
        raw_rotation_threshold = jump_cfg.get("rotation_threshold_rad")
        self.rotation_threshold_rad = (
            None if raw_rotation_threshold is None else float(raw_rotation_threshold)
        )
        if self.rotation_threshold_rad is not None:
            if not np.isfinite(self.rotation_threshold_rad) or self.rotation_threshold_rad <= 0.0:
                raise ValueError("action.jump_detection.rotation_threshold_rad must be finite and positive")
            if not self.action_type.startswith("eef") or not self.quat_segments:
                raise ValueError("Rotation jump detection requires an EEF quaternion layout")
            if any(
                start < 0 or length != 4 or start + length > self.action_dim
                for start, length in self.quat_segments
            ):
                raise ValueError("Rotation jump detection requires valid 4D quat_segments")
        raw_jump_mode = str(jump_cfg.get("mode", action_cfg.get("jump_mode", "error"))).lower()
        jump_mode_aliases = {
            "a": "error",
            "raise": "error",
            "fatal": "error",
            "error": "error",
            "b": "interpolate",
            "interp": "interpolate",
            "interpolate": "interpolate",
        }
        if raw_jump_mode not in jump_mode_aliases:
            raise ValueError(
                "action.jump_detection.mode must be 'error' or 'interpolate' "
                f"(aliases: a/b), got {raw_jump_mode!r}"
            )
        self.jump_mode = jump_mode_aliases[raw_jump_mode]
        if self.jump_mode == "interpolate" and self.jump_threshold <= 0.0:
            raise ValueError(
                "controller.layout.jump_threshold must be positive "
                f"when action.jump_detection.mode='interpolate', got {self.jump_threshold:.4f}"
            )

        mode = action_cfg.get("async_mode", "async")
        if mode not in ("sync", "async", "rtc"):
            raise ValueError(f"action.async_mode must be 'sync', 'async', or 'rtc', got {mode!r}")
        self.mode = mode

        self._last_plan_waypoint: Optional[tuple[float, np.ndarray]] = None

        # ``action_rate`` is used by the existing sync/RTC configs for plan-step
        # frequency. Treat it as the default chunk_rate so those configs can
        # switch to AsyncExecutor without duplicating the same number.
        chunk_rate = action_cfg.get("chunk_rate")
        if chunk_rate is None:
            chunk_rate = action_cfg.get("action_rate", 10)
        self.chunk_rate = float(chunk_rate)
        self.publish_rate = float(action_cfg.get("publish_rate", 50))
        self.async_min_remaining = int(action_cfg.get("async_min_remaining", 3))
        self.max_chunk_frames = action_cfg.get("max_chunk_frames", 24)
        if self.max_chunk_frames is not None and (
            type(self.max_chunk_frames) is not int or self.max_chunk_frames <= 0
        ):
            raise ValueError("action.max_chunk_frames must be a positive integer or None")

        blend_cfg = action_cfg.get("blend", {}) or {}
        self.blend_enabled = bool(blend_cfg.get("enabled", True))
        self.blend_curve = str(blend_cfg.get("curve", "linear"))
        self.blend_exp_k = float(blend_cfg.get("exp_k", 2.7))
        self.blend_ignore_indices = _parse_indices(blend_cfg.get("ignore_indices"))
        self.blend_quat_segments = self.quat_segments
        self.blend_method = "linear+slerp" if self.blend_quat_segments else "linear"
        self.blend_fn = plan_buffer.build_blend_function(
            self.blend_quat_segments,
            self.blend_ignore_indices,
        )

        interp_cfg = dict(action_cfg.get("interpolation", {}) or {})
        if interp_cfg.get("enabled", True) is False:
            raise ValueError("AsyncExecutor requires action.interpolation.enabled=True")
        interp_cfg.setdefault("class", _default_interpolation_class(self.action_type, self.quat_segments))
        interp_cfg.setdefault("publish_rate", self.publish_rate)
        interp_cfg.setdefault("action_rate", self.chunk_rate)
        if self.quat_segments:
            interp_cfg.setdefault("quat_segments", self.quat_segments)
        self.interpolation_class = str(interp_cfg.get("class"))
        self.interpolator = interpolation.build_interpolator_from_config(interp_cfg)

        filter_cfg = config.get("filter", {}) or {}
        self.filters = filters.SourceFilters(
            filter_cfg,
            quat_segments=_parse_segments(filter_cfg.get("quat_segments", self.quat_segments)),
            ignore_indices=_parse_indices(filter_cfg.get("ignore_indices", self.no_filter_indices)),
        )
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._inference_ready = threading.Event()
        self._inference_in_flight = False

        self._buffer: Optional[plan_buffer.PlanBuffer] = None
        self._dense: deque = deque()
        self._publish_thread: Optional[threading.Thread] = None
        self._last_consumed_plan_ts: Optional[float] = None
        self._last_commanded_action_ts: Optional[float] = None
        self._rotation_restart_pending = False
        self._dense_rotation_stop_at_end = False
        self._fatal_error: Optional[BaseException] = None
        self._publishing_frame = False
        self._control_source = "model"
        self.on_commanded_action: Optional[Callable[[np.ndarray], None]] = None

        rtc_cfg = action_cfg.get("rtc", {}) or {}
        # The anchor format is a policy wire contract, independent of robot normalization.
        self._rtc_anchor_enabled = self.mode == "rtc" and bool(rtc_cfg.get("include_anchor", False))
        self._rtc_delay = int(rtc_cfg.get("inference_delay", 5))
        logger.info(
            "AsyncExecutor init: mode=%s publish_rate=%.1fHz chunk_rate=%.1fHz "
            "async_min_remaining=%d blend=%s blend_method=%s blend_curve=%s blend_exp_k=%.3f "
            "blend_ignore_indices=%s "
            "filter=%s filter_apply_to=%s filter_type=%s filter_alpha=%.3f "
            "action_type=%s dim=%d interp=%s "
            "quat_segments=%s xyz_segments=%s no_filter_indices=%s "
            "jump_threshold=%.4f layout_jump_threshold=%.4f jump_mode=%s "
            "rotation_threshold_rad=%s",
            self.mode, self.publish_rate, self.chunk_rate,
            self.async_min_remaining, self.blend_enabled, self.blend_method, self.blend_curve, self.blend_exp_k,
            self.blend_ignore_indices,
            self.filters.enabled, self.filters.apply_to,
            self.filters.filter_type, self.filters.alpha, self.action_type,
            self.action_dim, self.interpolation_class,
            self.quat_segments, self.xyz_segments, self.no_filter_indices,
            self.jump_threshold, self.layout_jump_threshold, self.jump_mode,
            self.rotation_threshold_rad,
        )

        self.observation_buffer = ObservationBuffer.from_config(config, wire_config)
        self.on_action_step: Optional[Callable[[Observation], None]] = None
        self._obs_buffer_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Robot access and reset lifecycle
    # ------------------------------------------------------------------

    @property
    def fatal_error(self) -> Optional[BaseException]:
        """The publish failure that prevents further execution, if any."""
        return self._fatal_error

    @property
    def is_paused(self) -> bool:
        """Whether action publishing is paused by the current session."""
        return self._paused

    def start_controller(self) -> None:
        """Start the robot on the calling thread."""
        self.robot.start()

    def stop_controller(self) -> None:
        """Stop the robot after the execution worker has stopped."""
        self.robot.stop()

    def get_observation(self, *, require_cameras: bool = True):
        """Read the robot observation; recording may allow missing images."""
        if require_cameras:
            return self.robot.get_observation()
        return self.robot.get_observation(require_cameras=False)

    def controller_action_type(self) -> str:
        """Return the robot action representation."""
        return self.robot.action_type

    def seed_hold_state(self, state: np.ndarray) -> np.ndarray:
        with self._cond:
            self.last_commanded_action = np.asarray(state, dtype=np.float64).copy()
            return self.last_commanded_action.copy()

    def start(self):
        if self._fatal_error is not None:
            raise RuntimeError("AsyncExecutor cannot start after fatal error; call reset() before start()")
        if self._publish_thread is not None and self._publish_thread.is_alive():
            return
        # Bootstrap: allow first inference to fire immediately
        self._inference_ready.set()
        self._publish_thread = threading.Thread(
            target=self._publish_loop,
            daemon=True,
            name="AsyncExecutor-publish",
        )
        self._publish_thread.start()
        logger.info("AsyncExecutor: publish loop started")

    def pause(self):
        with self._cond:
            self._paused = True
            lifecycle_logger.info("Executor paused")
            # Rebuild in the publish thread after any in-flight frame finishes.
            self._rotation_restart_pending = True

    def resume(self):
        """Resume execution."""
        self._paused = False
        lifecycle_logger.info("Executor resumed")

    def _reset_rotation_interpolation(self):
        self._dense_rotation_stop_at_end = False
        if isinstance(self.interpolator, interpolation.EefCubicRotationInterpolation):
            self.interpolator.reset_rotation()

    def _restart_dense_rotation_locked(self):
        """Restart paused orientations, retaining scalar samples and plan times."""
        self._rotation_restart_pending = False
        if not isinstance(self.interpolator, interpolation.EefCubicRotationInterpolation):
            return
        self.interpolator.reset_rotation()
        if not self._dense or self.last_commanded_action is None:
            return
        rotations = self.interpolator.interpolate_rotations(
            self.last_commanded_action, self._dense[-1][0], num_steps=len(self._dense),
            stop_at_end=self._dense_rotation_stop_at_end,
        )
        for (frame, _), quats in zip(self._dense, rotations):
            for (start, length), quat in zip(self.interpolator.quat_segments, quats):
                frame[start:start + length] = quat

    def stop(self):
        self._running = False
        lifecycle_logger.info("Executor stopped")
        with self._cond:
            self._cond.notify_all()
        # Unblock anyone waiting on wait_ready_for_inference
        self._inference_ready.set()
        if self._publish_thread is not None and self._publish_thread.is_alive():
            self._publish_thread.join(timeout=1.0)

    def is_publish_thread_active(self) -> bool:
        thread = self._publish_thread
        return thread is not None and thread.is_alive()

    def wait_until_stopped(self, timeout: float = 1.0) -> bool:
        thread = self._publish_thread
        if thread is None:
            return True
        if thread.is_alive():
            thread.join(timeout=max(0.0, timeout))
        return not thread.is_alive()

    def wait_until_idle(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while True:
                if self._fatal_error is not None:
                    raise RuntimeError("AsyncExecutor publish loop failed") from self._fatal_error
                remaining = 0 if self._buffer is None else self._buffer.remaining()
                if remaining == 0 and not self._dense and not self._publishing_frame:
                    return True
                remaining_timeout = deadline - time.monotonic()
                if remaining_timeout <= 0:
                    return False
                self._cond.wait(timeout=min(0.1, remaining_timeout))

    def reset(self):
        self._paused = False
        self._running = True
        lifecycle_logger.info("Executor reset")
        with self._obs_buffer_lock:
            self.observation_buffer.reset()
        with self._cond:
            self._buffer = None
            self._dense.clear()
            self._inference_in_flight = False
            self._last_consumed_plan_ts = None
            self._last_plan_waypoint = None
            self._last_commanded_action_ts = None
            self._rotation_restart_pending = False
            self._dense_rotation_stop_at_end = False
            self._fatal_error = None
            self._publishing_frame = False
            self._control_source = "model"
        self._inference_ready.set()
        if hasattr(self.interpolator, "reset"):
            reset_fn = getattr(self.interpolator, "reset")
            if callable(reset_fn):
                reset_fn()
        self.filters.reset()

    @property
    def control_source(self) -> str:
        with self._cond:
            return self._control_source

    def _clamp_gripper_interpolation(
        self,
        segment: np.ndarray,
        start: np.ndarray,
        target: np.ndarray,
    ) -> None:
        """Keep every dense gripper sample inside its waypoint endpoints."""
        if not self.gripper_indices:
            return

        indices = np.asarray(self.gripper_indices, dtype=np.intp)
        lower = np.minimum(start[indices], target[indices])
        upper = np.maximum(start[indices], target[indices])
        segment[:, indices] = np.clip(
            segment[:, indices],
            lower[np.newaxis, :],
            upper[np.newaxis, :],
        )

    def discard_inference_result(self) -> None:
        """Mark an intentionally ignored policy response as completed."""
        with self._cond:
            self._inference_in_flight = False
            self._cond.notify_all()
        self._maybe_signal_inference()

    def on_policy_disconnected(self) -> None:
        """Drop the model buffer and retain the current hold position.

        Publishing runs outside the condition, so one already selected frame
        may complete.
        """
        with self._cond:
            self._buffer = None
            self._dense.clear()
            self._last_consumed_plan_ts = None
            self._last_plan_waypoint = None
            self._rotation_restart_pending = False
            self._reset_rotation_interpolation()
            self._inference_in_flight = False
            self._cond.notify_all()
        self._maybe_signal_inference()

    def _inference_ready_state_locked(self) -> tuple[bool, Dict[str, Any]]:
        buffer = self._buffer
        dense_len = len(self._dense)
        remaining = 0
        buffer_start = None
        buffer_end = None
        cursor = 0
        buffer_len = 0
        if buffer is None:
            ready = (dense_len == 0) if self.mode == "sync" else True
        else:
            remaining = buffer.remaining()
            cursor = buffer.cursor
            buffer_len = len(buffer.frames)
            if len(buffer.timestamps) > 0:
                buffer_start = float(buffer.timestamps[0])
                buffer_end = float(buffer.timestamps[-1])
            if self.mode == "sync":
                ready = (remaining == 0 and dense_len == 0)
            else:
                ready = remaining < self.async_min_remaining
        if self._inference_in_flight:
            ready = False
        return ready, {
            "remaining": remaining,
            "dense_len": dense_len,
            "cursor": cursor,
            "buffer_len": buffer_len,
            "buffer_start": buffer_start,
            "buffer_end": buffer_end,
        }

    def wait_ready_for_inference(self) -> None:
        while self._running:
            event_was_set = self._inference_ready.wait(timeout=0.1)
            if self._fatal_error is not None:
                raise RuntimeError("AsyncExecutor publish loop failed") from self._fatal_error
            with self._cond:
                if self._fatal_error is not None:
                    raise RuntimeError("AsyncExecutor publish loop failed") from self._fatal_error
                ready, state = self._inference_ready_state_locked()
                if not ready:
                    if event_was_set:
                        logger.debug(
                            "[ready] ignored stale inference_ready event: mode=%s "
                            "remaining=%d dense_len=%d cursor=%d buffer_len=%d "
                            "buffer_start=%s buffer_end=%s last_consumed_plan_ts=%s",
                            self.mode,
                            state["remaining"],
                            state["dense_len"],
                            state["cursor"],
                            state["buffer_len"],
                            "None" if state["buffer_start"] is None else f"{state['buffer_start']:.6f}",
                            "None" if state["buffer_end"] is None else f"{state['buffer_end']:.6f}",
                            "None" if self._last_consumed_plan_ts is None else f"{self._last_consumed_plan_ts:.6f}",
                        )
                    self._inference_ready.clear()
                    continue
                self._inference_ready.clear()
                # Consume readiness and mark the matching inference request
                # in-flight atomically. Otherwise the idle publish loop can
                # set ready again before SlaveAgent calls on_inference_started().
                self._inference_in_flight = True
                return
        if self._fatal_error is not None:
            raise RuntimeError("AsyncExecutor publish loop failed") from self._fatal_error
        raise RuntimeError("AsyncExecutor stopped before inference became ready")

    def _rtc_metadata_from_buffer_locked(
        self,
    ) -> tuple[Optional[np.ndarray], int]:
        """Read action_constraint and rtc_d from the live buffer (caller holds self._cond)."""
        buffer = self._buffer
        if buffer is None or buffer.cursor >= len(buffer.frames):
            action_constraint = None
            rtc_d = self._rtc_delay
        else:
            action_constraint = buffer.frames[buffer.cursor:].copy()
            rtc_d = min(self._rtc_delay, len(action_constraint))
        return action_constraint, rtc_d

    def _next_obs_plan_timestamp_locked(self, fallback_ts: Optional[float]) -> tuple[float, str]:
        """Return the plan timestamp that should label the next inference obs.

        ``Observation.timestamp`` is propagated back as ``Action.timestamp`` by
        the policy stack, and ``Action.timestamp`` is interpreted as action[0]'s
        plan time by this executor. Keep wall-clock capture time separate from
        this plan timestamp.
        """
        dt = 1.0 / self.chunk_rate
        buffer = self._buffer
        if buffer is not None and buffer.cursor < len(buffer.frames):
            return buffer.frame_ts(buffer.cursor), "buffer_next"
        if self._last_consumed_plan_ts is not None:
            return float(self._last_consumed_plan_ts + dt), "last_consumed_plus_dt"
        if fallback_ts is not None:
            return float(fallback_ts), "bootstrap_capture"
        return time.time(), "bootstrap_wall"

    def _prepend_rtc_anchor_locked(self, constraint, plan_ts):
        """Snapshot P_k + future plan; timestamps are plan times, not wall times."""
        if not self._rtc_anchor_enabled or constraint is None:
            return constraint, {}
        anchor = self._last_plan_waypoint
        buffer = self._buffer
        error = None
        if anchor is None or self._last_consumed_plan_ts is None:
            error = "missing previous consumed waypoint for nonempty RTC constraint"
        else:
            anchor_ts, anchor_frame = anchor
            timestamps = buffer.timestamps[buffer.cursor:]
            dt = 1.0 / self.chunk_rate
            # Epoch float64 timestamps have sub-microsecond rounding error.
            # No execution/transport-latency tolerance is permitted here.
            atol = 1e-6
            if (not np.isfinite(anchor_ts) or not np.isfinite(plan_ts)
                    or not np.all(np.isfinite(timestamps))):
                error = "nonfinite plan timestamp"
            elif abs(anchor_ts - self._last_consumed_plan_ts) > atol:
                error = "saved waypoint timestamp differs from consumed cursor timestamp"
            elif len(timestamps) != len(constraint):
                error = "constraint length differs from plan timestamp count"
            elif (abs(plan_ts - timestamps[0]) > atol
                  or not np.allclose(np.diff(np.r_[anchor_ts, timestamps]), dt,
                                     rtol=0., atol=atol)):
                error = (f"nonconsecutive RTC plan: anchor_ts={anchor_ts:.9f} "
                         f"next_ts={timestamps[0]:.9f} plan_ts={plan_ts:.9f} "
                         f"expected_dt={dt:.9f}")
            elif anchor_frame.shape != (self.action_dim,) or not np.all(np.isfinite(anchor_frame)):
                error = "invalid saved waypoint"
        if error is not None:
            exc = RuntimeError("[rtc-anchor] timestamp/anchor validation failed: " + error)
            logger.error("%s", exc)
            self._fatal_error = exc
            self._running = False
            self._inference_ready.set()
            self._cond.notify_all()
            raise exc
        return np.concatenate([anchor_frame[None, :], constraint], axis=0), {
            "rtc_constraint_format": "anchor_then_future_v1",
            "rtc_anchor_count": 1,
            "rtc_anchor_timestamp": float(anchor_ts),
            "action_constraint_timestamp": float(anchor_ts),
            "rtc_future_timestamp": float(plan_ts),
            "rtc_plan_dt": float(dt),
        }

    def prepare_obs(self, obs: Observation) -> Observation:
        capture_ts = getattr(obs, "timestamp", None)
        prepare_ts = time.time()
        anchor_metadata = {}
        with self._cond:
            plan_ts, source = self._next_obs_plan_timestamp_locked(capture_ts)
            _, ready_state = self._inference_ready_state_locked()
            if self.mode == "rtc":
                action_constraint, rtc_d = self._rtc_metadata_from_buffer_locked()
                action_constraint, anchor_metadata = self._prepend_rtc_anchor_locked(
                    action_constraint, plan_ts,
                )
            else:
                action_constraint, rtc_d = None, self._rtc_delay

        obs.kwargs = dict(obs.kwargs or {})
        # rtc_d counts future rows only; row 0 is never a locked future action.
        for key in ("rtc_constraint_format", "rtc_anchor_count", "rtc_anchor_timestamp",
                    "action_constraint_timestamp", "rtc_future_timestamp", "rtc_plan_dt"):
            obs.kwargs.pop(key, None)
        obs.kwargs.update(anchor_metadata)
        obs.kwargs["capture_timestamp"] = capture_ts
        obs.kwargs["prepare_timestamp"] = prepare_ts
        obs.kwargs["timestamp_semantics"] = "plan_t0"
        obs.kwargs["plan_timestamp_source"] = source
        obs.timestamp = plan_ts
        if self.mode == "rtc":
            obs.action_constraint = action_constraint
            obs.kwargs["rtc_d"] = int(rtc_d)
        logger.debug(
            "[obs-plan-ts] prepared obs for async action alignment: plan_ts=%.6f "
            "source=%s capture_ts=%s prepare_ts=%.6f plan_lag=%.6fs "
            "rtc_d=%s action_constraint=%s",
            plan_ts,
            source,
            "None" if capture_ts is None else f"{capture_ts:.6f}",
            prepare_ts,
            prepare_ts - plan_ts,
            "n/a" if self.mode != "rtc" else str(rtc_d),
            "None" if action_constraint is None else action_constraint.shape,
        )
        if self.mode == "sync" and source == "buffer_next":
            logger.warning(
                "[obs-plan-ts] sync mode prepared obs before buffer drained: "
                "plan_ts=%.6f remaining=%d dense_len=%d cursor=%d buffer_len=%d",
                plan_ts,
                ready_state["remaining"],
                ready_state["dense_len"],
                ready_state["cursor"],
                ready_state["buffer_len"],
            )
        with self._obs_buffer_lock:
            if self.observation_buffer.enabled:
                self.observation_buffer.seed(obs)
                obs.images = self.observation_buffer.to_images()
            else:
                obs.images = self.observation_buffer.prepare_current_images(obs.images)
        obs.image_format = self.observation_buffer.image_format
        obs.jpeg_quality = self.observation_buffer.jpeg_quality
        return obs

    def get_wire_config(self) -> WireConfig:
        """Return a snapshot of the current observation wire configuration."""
        with self._obs_buffer_lock:
            buffer = self.observation_buffer
            return WireConfig(
                video_length=buffer.video_length,
                video_action_rate=buffer.video_action_rate,
                image_format=buffer.image_format,
                jpeg_quality=buffer.jpeg_quality,
            )

    def apply_wire_config(self, wire_config: WireConfig) -> None:
        with self._obs_buffer_lock:
            self.observation_buffer.configure(wire_config)
        logger.info("AsyncExecutor wire_config applied: %s", wire_config.to_dict())

    def _on_action_step(self):
        """Capture one post-action observation for buffering and observers.

        Called once per waypoint consumed from the plan buffer. Runs in the
        background publish thread, so all buffer mutations are guarded by
        _obs_buffer_lock to prevent races with prepare_obs (inference thread).

        ``video_action_rate`` gates camera reads for the observation buffer:
        skipped steps do not call ``get_observation`` unless ``on_action_step``
        still needs a frame.
        """
        with self._obs_buffer_lock:
            capture_for_buffer = (
                self.observation_buffer.enabled
                and self.observation_buffer.should_capture_after_action()
            )
        need_hook = self.on_action_step is not None
        if not capture_for_buffer and not need_hook:
            return
        try:
            obs = self.robot.get_observation()
            if obs is None:
                return
            if capture_for_buffer:
                with self._obs_buffer_lock:
                    self.observation_buffer.record_after_action(obs)
            if need_hook:
                self.on_action_step(obs)
        except Exception as e:
            logger.warning(f"Action step observation hook failed: {e}")

    def on_inference_started(self):
        with self._cond:
            self._inference_in_flight = True

    def _validate_action_shape(self, action: Action) -> None:
        shape = np.asarray(action.action).shape
        valid = (
            (len(shape) == 1 and shape[0] == self.action_dim)
            or (len(shape) == 2 and shape[0] > 0 and shape[1] == self.action_dim)
        )
        if not valid:
            raise ValueError(
                f"Invalid action shape {shape}; expected ({self.action_dim},) "
                f"or (N, {self.action_dim}) with N > 0"
            )

    def prepare_action(self, action: Action) -> Action:
        """Validate and normalize a received action before observers inspect it.

        The returned action is ready for ``execute_prepared``. Normalization
        preserves metadata and changes no values outside the configured rule.
        """
        self._validate_action_shape(action)
        return self.robot.normalize_action(action)

    def execute(self, action: Action):
        """Receive an unprepared action."""
        return self.execute_prepared(self.prepare_action(action))

    def execute_prepared(self, action: Action):
        """Install a prepared policy action.

        Recheck its shape in case a caller replaced the data after preparation.
        """
        self._validate_action_shape(action)
        raw = np.asarray(action.action, dtype=np.float64)
        if raw.ndim == 1:
            raw = raw[np.newaxis, :]
        if self.max_chunk_frames is not None and len(raw) > self.max_chunk_frames:
            logger.info(
                "Truncate action chunk by configured limit: %d -> %d frames",
                len(raw), self.max_chunk_frames,
            )
            raw = raw[:self.max_chunk_frames].copy()
        if action.timestamp is None:
            raise RuntimeError("AsyncExecutor requires Action.timestamp for buffer alignment")
        t0 = action.timestamp
        dt = 1.0 / self.chunk_rate

        new_record = plan_buffer.PlanBuffer(t0=t0, dt=dt, frames=raw.copy(), cursor=0)
        ignored_stale = False
        stale_info: Dict[str, Any] = {"dropped_prefix": 0}
        merge_info: Dict[str, Any] = {"matched_idx": -1, "blended": 0, "appended": 0}
        buffer_len = 0
        remaining = 0

        with self._cond:
            self._log_incoming_action_spatial_summary(new_record, "incoming chunk")
            stale_info = new_record.drop_through(self._last_consumed_plan_ts)
            if stale_info.get("dropped_prefix", 0) and len(new_record.frames) > 0:
                self._log_incoming_action_spatial_summary(
                    new_record,
                    "effective chunk after consumed-prefix drop",
                )
            if len(new_record.frames) == 0:
                ignored_stale = True
                merge_info = {
                    "matched_idx": -1,
                    "blended": 0,
                    "appended": 0,
                    "ignored_stale": True,
                }
                buffer_len = len(self._buffer.frames) if self._buffer is not None else 0
                remaining = self._buffer.remaining() if self._buffer is not None else 0
                self._inference_in_flight = False
                self._cond.notify_all()
            elif self.mode == "sync":
                buffer_remaining = 0 if self._buffer is None else self._buffer.remaining()
                if buffer_remaining > 0 or len(self._dense) > 0:
                    # A duplicate response is recoverable. Never leave the
                    # executor permanently marked as inference-in-flight.
                    self._inference_in_flight = False
                    self._cond.notify_all()
                    raise RuntimeError(
                        "AsyncExecutor(sync) received a new action before the previous "
                        f"buffer was drained: remaining={buffer_remaining}, dense={len(self._dense)}"
                    )
            if not ignored_stale and (self._buffer is None or self._buffer.remaining() == 0):
                self._buffer = new_record
                merge_info = {
                    "initialized": True,
                    "matched_idx": new_record.cursor,
                    "blended": 0,
                    "appended": new_record.remaining(),
                    "buffer_len": len(new_record.frames),
                }
                buffer_len = len(self._buffer.frames) if self._buffer is not None else 0
                remaining = self._buffer.remaining() if self._buffer is not None else 0
                self._inference_in_flight = False
                self._cond.notify_all()
            elif not ignored_stale:
                if self._buffer is None:
                    raise RuntimeError("AsyncExecutor internal error: missing buffer during merge")
                merge_info = self._merge_in_place(self._buffer, new_record)
                buffer_len = len(self._buffer.frames) if self._buffer is not None else 0
                remaining = self._buffer.remaining() if self._buffer is not None else 0
                self._inference_in_flight = False
                self._cond.notify_all()

        self._maybe_signal_inference()
        # if stale_info.get("dropped_prefix", 0):
        #     logger.warning(
        #         "Dropped consumed action prefix before merge: original_t0=%.6f "
        #         "cutoff_ts=%.6f dropped=%d remaining=%d new_t0=%s",
        #         stale_info["original_t0"],
        #         stale_info["cutoff_ts"],
        #         stale_info["dropped_prefix"],
        #         stale_info["remaining_frames"],
        #         "n/a" if stale_info.get("new_t0") is None else f"{stale_info['new_t0']:.6f}",
        #     )
        if ignored_stale:
            logger.warning(
                "Ignoring fully stale action chunk: t0=%.6f frames=%d "
                "last_consumed_plan_ts=%.6f mode=%s",
                t0,
                len(raw),
                stale_info.get("cutoff_ts", float("nan")),
                self.mode,
            )
            return False
        logger.debug(
            "Action merged: t0=%.4f frames=%d buffer_len=%d remaining=%d "
            "matched_idx=%s blended=%s appended=%s mode=%s",
            t0, len(new_record.frames), buffer_len, remaining,
            merge_info.get("matched_idx"), merge_info.get("blended"), merge_info.get("appended"), self.mode,
        )
        return True

    # ------------------------------------------------------------------
    # Publish thread
    # ------------------------------------------------------------------

    def _mark_fatal_error(self, exc: BaseException):
        with self._cond:
            if self._fatal_error is None:
                self._fatal_error = exc
            self._running = False
            self._inference_ready.set()
            self._cond.notify_all()

    def _publish_loop(self):
        period = 1.0 / self.publish_rate
        next_tick = time.monotonic()
        logger.info("AsyncExecutor publish loop running at %.1fHz", self.publish_rate)
        while self._running:
            if self._paused:
                next_tick = max(next_tick + period, time.monotonic())
                self._sleep_to(next_tick)
                continue

            frame = None
            frame_ts = None
            waypoint_consumed = False
            fresh_frame = False
            with self._cond:
                try:
                    if self._paused:
                        continue
                    if self._rotation_restart_pending:
                        self._restart_dense_rotation_locked()
                    if self._dense:
                        frame, frame_ts = self._dense.popleft()
                    else:
                        item = self._refill_dense_and_pop_locked()
                        if item is not None:
                            frame, frame_ts = item
                            waypoint_consumed = True

                    fresh_frame = frame is not None
                    if fresh_frame:
                        self._publishing_frame = True
                        self._control_source = "model"
                    elif self.last_commanded_action is not None:
                        if self._control_source == "model":
                            if isinstance(self.interpolator, interpolation.EefCubicRotationInterpolation):
                                self.interpolator.reset_rotation()
                            self._dense_rotation_stop_at_end = False
                        self._control_source = "model_hold"
                    frame_source = self._control_source
                except Exception as exc:
                    self._fatal_error = exc
                    self._running = False
                    self._inference_ready.set()
                    self._cond.notify_all()
                    logger.error("AsyncExecutor publish loop fatal error", exc_info=True)
                    raise

            if frame is None and self.last_commanded_action is not None:
                # No fresh action — hold last commanded position to avoid arm drop.
                frame = self.last_commanded_action
                frame_ts = self._last_commanded_action_ts

            if frame is not None:
                try:
                    self._send_to_controller(frame, frame_ts, frame_source)
                except Exception as exc:
                    self._mark_fatal_error(exc)
                    logger.error("AsyncExecutor publish loop fatal error", exc_info=True)
                    raise
                finally:
                    if fresh_frame:
                        with self._cond:
                            self._publishing_frame = False
                            self._cond.notify_all()

            if waypoint_consumed:
                self._on_action_step()

            self._maybe_signal_inference()

            next_tick += period
            now = time.monotonic()
            if now - next_tick > 3 * period:
                # Far behind schedule — clamp the backlog rather than fire-burst,
                # but keep up to 3 periods of catch-up so transient sleep jitter
                # self-corrects instead of permanently lowering the rate.
                next_tick = now - 3 * period
            self._sleep_to(next_tick)

        logger.info("AsyncExecutor publish loop exited")

    @staticmethod
    def _sleep_to(deadline: float):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(remaining)

    def _send_to_controller(
        self,
        frame: np.ndarray,
        timestamp: Optional[float] = None,
        control_source: Optional[str] = None,
    ):
        out = np.asarray(frame, dtype=np.float64)
        try:
            action_ts = None if timestamp is None else float(timestamp)
            self.robot.publish_action(
                Action(
                    action=out,
                    timestamp=action_ts,
                    control_source=control_source or self._control_source,
                )
            )
            self.last_commanded_action = np.asarray(out, dtype=np.float64).copy()
            self._last_commanded_action_ts = action_ts
            callback = self.on_commanded_action
            if callback is not None:
                try:
                    callback(self.last_commanded_action.copy())
                except Exception:
                    logger.warning("on_commanded_action callback failed", exc_info=True)
        except Exception as e:
            raise RuntimeError(f"publish_action failed (action_type={self.action_type})") from e

    # ------------------------------------------------------------------
    # Buffer management (caller holds self._cond)
    # ------------------------------------------------------------------

    def log_action_vs_observation(self, action, state, timestamp, step) -> None:
        diagnostics.log_action_vs_observation(
            logger, action, state, timestamp, step,
            dim=self.action_dim, segments=self.xyz_segments,
        )

    def _log_incoming_action_spatial_summary(
        self, record: plan_buffer.PlanBuffer, label: str,
    ) -> None:
        diagnostics.log_incoming_action_spatial_summary(
            logger, record.frames, record.t0, label,
            action_type=self.action_type, dim=self.action_dim,
            segments=self.xyz_segments, ignore_indices=self.no_filter_indices,
            last_commanded_action=self.last_commanded_action,
            last_consumed_plan_ts=self._last_consumed_plan_ts,
        )

    def _detect_dense_position_jump(
        self,
        start: np.ndarray,
        target: np.ndarray,
        raw_target: np.ndarray,
        target_ts: float,
        cursor: int,
        buffer_len: int,
    ) -> Dict[str, Any]:
        """Return jump-check details for the selected action representation."""
        if self.action_type == "qpos":
            return self._qpos_jump_info(start, target, target_ts, cursor, buffer_len)
        if self.action_type.startswith("eef") and (
            self.xyz_segments or self.rotation_threshold_rad is not None
        ):
            return self._eef_jump_info(start, target, raw_target, target_ts, cursor, buffer_len)
        return {"jump": False, "kind": "none"}

    def _qpos_jump_info(
        self,
        start: np.ndarray,
        target: np.ndarray,
        target_ts: float,
        cursor: int,
        buffer_len: int,
    ) -> Dict[str, Any]:
        start = np.asarray(start, dtype=np.float64).reshape(-1)
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        dim = min(len(start), len(target), self.action_dim)
        if dim <= 0:
            logger.warning(
                "Skip qpos jump check for unexpected dims: start=%d target=%d",
                len(start), len(target),
            )
            return {"jump": False, "kind": "qpos", "skipped": True}

        ignore = set(i for i in self.no_filter_indices if 0 <= i < dim)
        active = [i for i in range(dim) if i not in ignore]
        if not active:
            active = list(range(dim))
        delta_by_dim = {i: float(abs(target[i] - start[i])) for i in active}
        max_idx, max_delta = max(delta_by_dim.items(), key=lambda item: item[1])

        return {
            "jump": max_delta > self.jump_threshold,
            "kind": "qpos",
            "metric": max_delta,
            "max_idx": max_idx,
            "target_ts": target_ts,
            "cursor": cursor,
            "buffer_len": buffer_len,
            "deltas": delta_by_dim,
            "start_joints": diagnostics.qpos_dict(start, self.action_dim),
            "target_joints": diagnostics.qpos_dict(target, self.action_dim),
        }

    def _eef_jump_info(
        self,
        start: np.ndarray,
        target: np.ndarray,
        raw_target: np.ndarray,
        target_ts: float,
        cursor: int,
        buffer_len: int,
    ) -> Dict[str, Any]:
        start = np.asarray(start, dtype=np.float64).reshape(-1)
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        raw_target = np.asarray(raw_target, dtype=np.float64).reshape(-1)
        if not self.xyz_segments and self.rotation_threshold_rad is None:
            return {"jump": False, "kind": "eef"}
        if len(start) < self.action_dim or len(target) < self.action_dim:
            logger.warning(
                "Skip EEF pose jump check for unexpected dims: start=%d target=%d expected=%d",
                len(start), len(target), self.action_dim,
            )
            return {"jump": False, "kind": "eef", "skipped": True}

        distances = {}
        max_name = ""
        max_dist = 0.0
        for i, (start_idx, length) in enumerate(self.xyz_segments):
            end = start_idx + length
            if end > len(start) or end > len(target):
                continue
            name = f"xyz_{i}"
            dist = float(np.linalg.norm(target[start_idx:end] - start[start_idx:end]))
            distances[name] = dist
            if dist > max_dist:
                max_name = name
                max_dist = dist

        rotation_angles = {}
        if self.rotation_threshold_rad is not None:
            for i, (start_idx, length) in enumerate(self.quat_segments):
                end = start_idx + length
                try:
                    rotation_angles[f"quat_{i}"] = interpolation.quaternion_angle(
                        start[start_idx:end], target[start_idx:end],
                    )
                except ValueError as exc:
                    raise ValueError(f"Invalid EEF quaternion quat_{i}: {exc}") from exc
        rotation_max_name, rotation_metric = max(
            rotation_angles.items(), key=lambda item: item[1], default=("", 0.0),
        )
        position_jump = max_dist > self.jump_threshold
        rotation_jump = (
            self.rotation_threshold_rad is not None
            and rotation_metric > self.rotation_threshold_rad
            and not np.isclose(rotation_metric, self.rotation_threshold_rad, rtol=1e-12, atol=0.0)
        )
        start_to_raw_target = (
            None
            if len(raw_target) < self.action_dim
            else diagnostics.xyz_distances(start, raw_target, self.xyz_segments)
        )
        return {
            "jump": position_jump or rotation_jump,
            "kind": "eef",
            "metric": max_dist,
            "position_jump": position_jump,
            "rotation_jump": rotation_jump,
            "rotation_metric": rotation_metric,
            "rotation_angles": rotation_angles,
            "rotation_max_name": rotation_max_name,
            "max_name": max_name,
            "target_ts": target_ts,
            "cursor": cursor,
            "buffer_len": buffer_len,
            "distances": distances,
            "start_xyz": diagnostics.xyz_dict(start, self.xyz_segments),
            "target_xyz": diagnostics.xyz_dict(target, self.xyz_segments),
            "raw_target_xyz": diagnostics.xyz_dict(raw_target, self.xyz_segments),
            "start_to_raw_target": start_to_raw_target,
        }

    def _handle_dense_jump_result(self, info: Dict[str, Any]) -> Optional[int]:
        """Handle a jump detection result and return a per-call dense step override."""
        if not info.get("jump", False):
            return None
        if self.jump_mode == "error":
            raise RuntimeError(diagnostics.format_dense_jump_error(
                info, jump_threshold=self.jump_threshold,
                rotation_threshold_rad=self.rotation_threshold_rad,
                last_consumed_plan_ts=self._last_consumed_plan_ts,
            ))
        if self.jump_mode == "interpolate":
            metric = float(info.get("metric", 0.0))
            base_steps = self._default_dense_steps()
            dense_steps = self._dense_jump_steps(info)
            step_scale = dense_steps / base_steps
            logger.warning(
                "Dense interpolation jump handled by dynamic dense steps: "
                "kind=%s metric=%.4f jump_threshold=%.4f "
                "rotation_part=%s rotation_angle_rad=%s rotation_threshold_rad=%s "
                "base_steps=%d scale=%.3f dense_steps=%d",
                info.get("kind"),
                metric,
                self.jump_threshold,
                info.get("rotation_max_name"),
                info.get("rotation_metric"),
                self.rotation_threshold_rad,
                base_steps,
                step_scale,
                dense_steps,
            )
            return dense_steps
        raise RuntimeError(f"Unsupported jump handling mode: {self.jump_mode!r}")

    def _dense_jump_steps(self, info):
        """Pure step estimate, shared with waypoint timing previews."""
        if not info.get("jump", False):
            return None
        metric = float(info.get("metric", 0.0))
        base_steps = self._default_dense_steps()
        step_scale = max(1.0, metric / self.jump_threshold)
        dense_steps = max(base_steps, int(np.ceil(base_steps * step_scale)))
        if info.get("kind") == "eef" and self.rotation_threshold_rad is not None:
            rotation_steps = base_steps * (info["rotation_metric"] / self.rotation_threshold_rad)
            # Quaternion roundoff at an integer count must not add a frame.
            nearest_steps = round(rotation_steps)
            if np.isclose(rotation_steps, nearest_steps, rtol=1e-12, atol=0.0):
                rotation_steps = nearest_steps
            dense_steps = max(dense_steps, int(np.ceil(rotation_steps)))
            step_scale = max(step_scale, rotation_steps / base_steps)
        return dense_steps

    def _default_dense_steps(self) -> int:
        steps = getattr(self.interpolator, "steps", None)
        if steps is None:
            steps = int(self.publish_rate / self.chunk_rate)
        return max(1, int(steps))

    def _dense_timestamps(self, target_ts: float, plan_dt: float, n_steps: int) -> np.ndarray:
        if n_steps <= 0:
            return np.empty((0,), dtype=np.float64)
        return np.linspace(target_ts - plan_dt, target_ts, n_steps + 1, dtype=np.float64)[1:]

    def _refill_dense_and_pop_locked(self) -> Optional[tuple[np.ndarray, float]]:
        buffer = self._buffer
        if buffer is None or buffer.cursor >= len(buffer.frames):
            self._buffer = None
            return None
        target_ts = buffer.frame_ts(buffer.cursor)
        raw_target = np.asarray(buffer.frames[buffer.cursor], dtype=np.float64)
        if self.last_commanded_action is not None:
            start = np.asarray(self.last_commanded_action, dtype=np.float64)
        else:
            start = np.asarray(raw_target, dtype=np.float64)

        dense_steps = None
        if self.jump_mode == "interpolate":
            info = self._detect_dense_position_jump(
                start,
                raw_target,
                raw_target,
                target_ts,
                buffer.cursor,
                len(buffer.frames),
            )
            dense_steps = self._handle_dense_jump_result(info)

        # Rollout filtering remains at waypoint rate, before interpolation.
        target = (
            self.filters.rollout.update(raw_target)
            if self.filters.rollout is not None
            else raw_target
        )
        if self.jump_mode == "error":
            info = self._detect_dense_position_jump(
                start,
                target,
                raw_target,
                target_ts,
                buffer.cursor,
                len(buffer.frames),
            )
            self._handle_dense_jump_result(info)
        interpolation_kwargs = {}
        if isinstance(self.interpolator, interpolation.EefCubicRotationInterpolation):
            # Sync waits for this entire plan and dense queue before inference.
            # Ordinary waypoints and async/RTC tails keep their through velocity.
            interpolation_kwargs["stop_at_end"] = self.mode == "sync" and buffer.remaining() == 1
            if interpolation_kwargs["stop_at_end"] and self.xyz_segments:
                # Preserve the scalar cubic's default endpoint velocities except
                # for Cartesian positions, which must stop before sync waits.
                steps = self._default_dense_steps() if dense_steps is None else dense_steps
                duration = steps / self.interpolator.publish_rate
                end_velocity = (np.asarray(target, dtype=np.float64) - start) / duration
                for xyz_start, xyz_length in self.xyz_segments:
                    end_velocity[xyz_start:xyz_start + xyz_length] = 0.0
                interpolation_kwargs["end_velocity"] = end_velocity
        seg = self.interpolator.interpolate(
            start,
            np.asarray(target, dtype=np.float64),
            num_steps=dense_steps,
            **interpolation_kwargs,
        )
        self._dense_rotation_stop_at_end = interpolation_kwargs.get("stop_at_end", False)
        if seg.ndim == 1:
            seg = seg[np.newaxis, :]
        self._clamp_gripper_interpolation(
            seg,
            start,
            target,
        )
        dense_ts = self._dense_timestamps(target_ts, buffer.dt, len(seg))
        for f, frame_ts in zip(seg, dense_ts):
            self._dense.append((np.asarray(f, dtype=np.float64), float(frame_ts)))
        buffer.cursor += 1
        self._last_consumed_plan_ts = target_ts
        self._last_plan_waypoint = (float(target_ts), raw_target.copy())
        if buffer.cursor >= len(buffer.frames):
            self._buffer = None
        return self._dense.popleft() if self._dense else None

    def _merge_in_place(self, buffer: plan_buffer.PlanBuffer, new: plan_buffer.PlanBuffer) -> Dict[str, Any]:
        """Merge a new action into the plan buffer using timestamp alignment."""
        blend_fn = self.blend_fn if self.blend_enabled else None
        info = plan_buffer.merge_action_into_buffer(buffer, new, blend_fn, self.blend_curve, self.blend_exp_k)
        logger.debug(
            "[align] blend_method=%s curve=%s new_t0=%.6f matched_old_idx=%d "
            "matched_old_ts=%.6f time_delta=%+.6fs (%+.2fms) "
            "(cursor=%d, len=%d) blended=%d appended=%d",
            self.blend_method, self.blend_curve,
            info["new_t0"], info["matched_idx"],
            info["matched_ts"], info["time_delta"], info["time_delta_ms"],
            buffer.cursor, len(buffer.frames), info["blended"], info["appended"],
        )
        return info

    def _maybe_signal_inference(self):
        with self._cond:
            ready, state = self._inference_ready_state_locked()
            if ready:
                if not self._inference_ready.is_set():
                    logger.debug(
                        "[ready] set inference ready: mode=%s remaining=%d "
                        "async_min_remaining=%d dense_len=%d cursor=%d buffer_len=%d "
                        "buffer_start=%s buffer_end=%s last_consumed_plan_ts=%s now=%.6f",
                        self.mode,
                        state["remaining"],
                        self.async_min_remaining,
                        state["dense_len"],
                        state["cursor"],
                        state["buffer_len"],
                        "None" if state["buffer_start"] is None else f"{state['buffer_start']:.6f}",
                        "None" if state["buffer_end"] is None else f"{state['buffer_end']:.6f}",
                        "None" if self._last_consumed_plan_ts is None else f"{self._last_consumed_plan_ts:.6f}",
                        time.time(),
                    )
                self._inference_ready.set()
