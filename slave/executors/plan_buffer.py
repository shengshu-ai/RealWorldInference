"""Timestamped action plans and chunk alignment, replacement, and blending."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np

import utils.interpolation as interpolation
from utils.logging_utils import setup_logger

logger = setup_logger("AsyncExecutor")

BlendFn = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


@dataclass
class PlanBuffer:
    """Timestamped plan-frame buffer with a consumption cursor."""
    t0: float
    dt: float
    frames: np.ndarray
    cursor: int = 0
    timestamps: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.frames = np.asarray(self.frames, dtype=np.float64)
        if self.frames.ndim == 1:
            self.frames = self.frames[np.newaxis, :]
        self._refresh_timestamps()

    def _refresh_timestamps(self):
        self.timestamps = self.t0 + np.arange(len(self.frames), dtype=np.float64) * self.dt

    def frame_ts(self, i: int) -> float:
        return float(self.timestamps[i])

    def all_ts(self) -> np.ndarray:
        return self.timestamps

    def remaining(self) -> int:
        return max(0, len(self.frames) - self.cursor)

    def append(self, frames: np.ndarray):
        frames = np.asarray(frames, dtype=np.float64)
        if frames.ndim == 1:
            frames = frames[np.newaxis, :]
        if len(frames) == 0:
            return
        self.frames = np.concatenate([self.frames, frames], axis=0)
        self._refresh_timestamps()

    def drop_through(self, cutoff_ts: float | None) -> Dict[str, Any]:
        """Drop an incoming chunk prefix through the consumed timestamp.

        The publish loop consumes plan waypoints into the dense interpolation
        queue. Once a waypoint timestamp has been consumed, a later arriving
        action chunk must not reintroduce frames at or before that timestamp.
        """
        if cutoff_ts is None or len(self.frames) == 0:
            return {"dropped_prefix": 0}

        eps = self.dt * 1e-3
        drop_count = int(np.searchsorted(self.timestamps, cutoff_ts + eps, side="right"))
        if drop_count <= 0:
            return {"dropped_prefix": 0}

        original_t0 = self.t0
        if drop_count >= len(self.frames):
            self.frames = self.frames[:0]
            self.timestamps = self.timestamps[:0]
            self.cursor = 0
            return {
                "dropped_prefix": drop_count,
                "remaining_frames": 0,
                "original_t0": original_t0,
                "cutoff_ts": cutoff_ts,
                "new_t0": None,
            }

        self.t0 = float(self.timestamps[drop_count])
        self.frames = self.frames[drop_count:].copy()
        self.cursor = 0
        self._refresh_timestamps()
        return {
            "dropped_prefix": drop_count,
            "remaining_frames": len(self.frames),
            "original_t0": original_t0,
            "cutoff_ts": cutoff_ts,
            "new_t0": self.t0,
        }

    def compact_consumed(self):
        """Drop consumed frames so buffer.timestamps[0] is the current start."""
        if self.cursor <= 0:
            return
        if self.cursor >= len(self.frames):
            self.frames = self.frames[:0]
            self.timestamps = self.timestamps[:0]
            self.cursor = 0
            return
        self.t0 = float(self.timestamps[self.cursor])
        self.frames = self.frames[self.cursor:].copy()
        self.cursor = 0
        self._refresh_timestamps()


def _blend_alpha(alpha: float, blend_curve: str, exp_k: float = 2.7) -> float:
    """Map linear progress [0, 1] to a blend weight for the selected curve.

    ``exp_k`` only affects the ``"exp"`` curve: it is the ease-out strength knob.
    Larger ``k`` makes the new action's weight rise faster at the start and flatten
    toward ~0 slope at the end; ``k -> 0`` degenerates to ``linear``.
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blend_curve = (blend_curve or "linear").lower()
    if blend_curve in ("linear", "lerp"):
        return alpha
    if blend_curve == "smoothstep":
        return alpha * alpha * (3.0 - 2.0 * alpha)
    if blend_curve == "cosine":
        return 0.5 - 0.5 * np.cos(np.pi * alpha)
    if blend_curve in ("ease_out_cubic", "easeout_cubic"):
        return 1.0 - (1.0 - alpha) ** 3
    if blend_curve == "exp":
        # Tunable exponential ease-out: w = (1 - e^{-k*alpha}) / (1 - e^{-k}).
        # Strictly maps [0, 1] -> [0, 1] (0->0, 1->1), monotonic increasing.
        # k controls strength: larger k -> sharper start / flatter end;
        # k -> 0 degenerates to linear (handled explicitly to avoid 0/0).
        k = float(exp_k)
        if abs(k) < 1e-9:
            return alpha
        return float((1.0 - np.exp(-k * alpha)) / (1.0 - np.exp(-k)))
    raise ValueError(f"Unsupported blend.curve={blend_curve!r}")


def _blend_alpha_at_index(i: int, n_interp: int, blend_curve: str, exp_k: float = 2.7) -> float:
    """Return blend weight for an overlap index.

    ``smoothstep_midpoint`` matches endpoint-inclusive smoothstep for multi-frame
    overlaps, but uses the midpoint when only one frame overlaps to avoid a hard
    old/new cut.
    """
    blend_curve = (blend_curve or "linear").lower()
    if blend_curve in ("smoothstep_midpoint", "smoothstep_mid"):
        if n_interp == 1:
            return _blend_alpha(0.5, "smoothstep")
        return _blend_alpha(i / max(1, n_interp - 1), "smoothstep")
    return _blend_alpha(i / max(1, n_interp - 1), blend_curve, exp_k)


def _linear_blend(old: np.ndarray, new: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * old + alpha * new


def _quat_slerp_blend(
    old: np.ndarray,
    new: np.ndarray,
    alpha: float,
    quat_segments: list[tuple[int, int]],
) -> np.ndarray:
    blended = _linear_blend(old, new, alpha)
    for start, length in quat_segments:
        end = start + length
        if length != 4 or end > len(blended):
            logger.warning("Skip invalid quat blend segment: start=%s length=%s dim=%s", start, length, len(blended))
            continue
        blended[start:end] = interpolation.slerp(old[start:end], new[start:end], alpha)
    return blended


def build_blend_function(
    quat_segments: list[tuple[int, int]],
    ignore_indices: Optional[list[int]] = None,
) -> BlendFn:
    """Build waypoint-buffer fusion from action layout.

    Non-quaternion dimensions are linearly blended. Quaternion segments use
    SLERP so EEF orientation stays on the unit sphere. Ignored dimensions take
    the new action directly.
    """
    ignored = tuple(ignore_indices or ())

    def blend(old: np.ndarray, new: np.ndarray, alpha: float) -> np.ndarray:
        if quat_segments:
            blended = _quat_slerp_blend(old, new, alpha, quat_segments)
        else:
            blended = _linear_blend(old, new, alpha)
        valid_ignored = [i for i in ignored if 0 <= i < len(blended)]
        if valid_ignored:
            blended[valid_ignored] = new[valid_ignored]
        return blended

    return blend


def _nearest_timestamp_index(timestamps: np.ndarray, target_t: float) -> int:
    """Find nearest timestamp index via binary search."""
    right = int(np.searchsorted(timestamps, target_t, side="left"))
    candidates = [i for i in (right - 1, right) if 0 <= i < len(timestamps)]
    if not candidates:
        raise RuntimeError("Cannot align action with an empty buffer")
    return min(candidates, key=lambda i: abs(float(timestamps[i]) - target_t))


def merge_action_into_buffer(
    buffer: PlanBuffer,
    new: PlanBuffer,
    blend_fn: Optional[BlendFn],
    blend_curve: str = "linear",
    exp_k: float = 2.7,
) -> Dict[str, Any]:
    """Merge a new action plan into an existing timestamped buffer.

    Alignment uses a binary search for the buffer frame nearest to the new
    action's first timestamp. Since both trajectories have fixed dt, later
    frames advance by index from that matched frame.
    """
    if len(new.frames) == 0:
        return {"matched_idx": -1, "blended": 0, "appended": 0}
    if len(buffer.frames) == 0 or buffer.remaining() == 0:
        buffer.t0 = new.t0
        buffer.frames = new.frames.copy()
        buffer.cursor = 0
        buffer._refresh_timestamps()
        return {"matched_idx": 0, "blended": 0, "appended": len(new.frames), "initialized": True}

    buffer.compact_consumed()
    if len(buffer.frames) == 0:
        buffer.t0 = new.t0
        buffer.frames = new.frames.copy()
        buffer.cursor = 0
        buffer._refresh_timestamps()
        return {"matched_idx": 0, "blended": 0, "appended": len(new.frames), "initialized": True}

    buffer_ts = buffer.timestamps
    new_t0 = float(new.timestamps[0])
    buffer_start = float(buffer_ts[0])
    buffer_end = float(buffer_ts[-1])
    eps = buffer.dt * 1e-3
    if new_t0 < buffer_start - eps:
        stale = int(np.ceil((buffer_start - new_t0 - eps) / new.dt))
        if stale >= len(new.frames):
            return {
                "matched_idx": -1,
                "new_t0": new_t0,
                "matched_ts": buffer_start,
                "time_delta": new_t0 - buffer_start,
                "time_delta_ms": (new_t0 - buffer_start) * 1000.0,
                "blended": 0,
                "appended": 0,
                "buffer_len": len(buffer.frames),
                "dropped_stale": len(new.frames),
                "ignored_stale": True,
            }
        logger.warning(
            "Incoming action starts before buffer start; dropping stale prefix: "
            "new_t0=%.6f buffer_start=%.6f delta=%+.6fs dropped=%d",
            new_t0, buffer_start, new_t0 - buffer_start, stale,
        )
        new.t0 = new_t0 + stale * new.dt
        new.frames = new.frames[stale:].copy()
        new.cursor = 0
        new._refresh_timestamps()
        new_t0 = float(new.timestamps[0])
    if new_t0 > buffer_end + eps:
        gap_s = new_t0 - buffer_end
        logger.warning(
            "Incoming action starts after buffer end; reinitializing buffer: "
            "new_t0=%.6f buffer_end=%.6f gap=%+.6fs",
            new_t0,
            buffer_end,
            gap_s,
        )
        buffer.t0 = new.t0
        buffer.frames = new.frames.copy()
        buffer.cursor = 0
        buffer._refresh_timestamps()
        return {
            "matched_idx": 0,
            "new_t0": new_t0,
            "matched_ts": buffer_end,
            "time_delta": gap_s,
            "time_delta_ms": gap_s * 1000.0,
            "blended": 0,
            "appended": len(new.frames),
            "buffer_len": len(buffer.frames),
            "reinitialized_after_gap": True,
        }

    matched_idx = _nearest_timestamp_index(buffer_ts, new_t0)
    matched_ts = float(buffer_ts[matched_idx])
    time_delta = new_t0 - matched_ts

    overlap = min(len(new.frames), len(buffer.frames) - matched_idx)
    appended = max(0, len(new.frames) - overlap)
    if overlap > 0:
        if blend_fn is None:
            buffer.frames[matched_idx:matched_idx + overlap] = new.frames[:overlap]
        else:
            for i in range(overlap):
                alpha = _blend_alpha_at_index(i, overlap, blend_curve, exp_k)
                buf_idx = matched_idx + i
                buffer.frames[buf_idx] = blend_fn(buffer.frames[buf_idx], new.frames[i], alpha)

    if appended:
        buffer.append(new.frames[overlap:])

    return {
        "matched_idx": matched_idx,
        "new_t0": new_t0,
        "matched_ts": matched_ts,
        "time_delta": time_delta,
        "time_delta_ms": time_delta * 1000.0,
        "blended": overlap,
        "appended": appended,
        "buffer_len": len(buffer.frames),
    }
