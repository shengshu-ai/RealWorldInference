"""Log action timing and spatial safety diagnostics."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from utils.logging_utils import setup_logger

logger = setup_logger("SlaveAgent")


def xyz_dict(vector, segments):
    """Summarize configured position segments without assuming a robot layout."""
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    return {
        f"xyz_{index}": [round(float(x), 6) for x in vector[start:start + length]]
        for index, (start, length) in enumerate(segments)
        if start + length <= len(vector)
    }


def xyz_distances(first, second, segments):
    """Compare the same configured position segments in two action states."""
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    return {
        f"xyz_{index}": float(np.linalg.norm(
            second[start:start + length] - first[start:start + length],
        ))
        for index, (start, length) in enumerate(segments)
        if start + length <= len(first) and start + length <= len(second)
    }


def qpos_dict(vec: np.ndarray, dim: int) -> dict[str, list[float]]:
    """Summarize configured joint fields for diagnostics."""
    vec = np.asarray(vec, dtype=np.float64).reshape(-1)
    if len(vec) == 0:
        return {}
    return {"all": [round(float(x), 4) for x in vec[:dim]]}


def qpos_distances(
    a: np.ndarray, b: np.ndarray, dim: int, ignore_indices: list[int],
) -> dict[str, float]:
    """Report the largest delta among the configured active joint fields."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    dim = min(len(a), len(b), dim)
    if dim <= 0:
        return {}
    ignore = set(i for i in ignore_indices if 0 <= i < dim)
    active = [i for i in range(dim) if i not in ignore]
    if not active:
        active = list(range(dim))
    deltas = np.abs(b[active] - a[active])
    if len(deltas) == 0:
        return {}
    max_pos = int(np.argmax(deltas))
    max_idx = active[max_pos]
    return {"max_abs": float(deltas[max_pos]), "max_idx": float(max_idx)}


def log_incoming_action_spatial_summary(
    logger: logging.Logger,
    frames: np.ndarray,
    timestamp: float,
    label: str,
    *,
    action_type: str,
    dim: int,
    segments: list[tuple[int, int]],
    ignore_indices: list[int],
    last_commanded_action: np.ndarray | None,
    last_consumed_plan_ts: float | None,
) -> None:
    """Log chunk endpoints and their distance from the last command."""
    if len(frames) == 0:
        return

    first = np.asarray(frames[0], dtype=np.float64)
    last = np.asarray(frames[-1], dtype=np.float64)
    last_cmd = (
        np.asarray(last_commanded_action, dtype=np.float64).copy()
        if last_commanded_action is not None
        else None
    )

    if action_type == "qpos":
        logger.debug(
            "[action-spatial] %s: t0=%.6f frames=%d first_joints=%s last_joints=%s "
            "first_from_last_cmd=%s last_consumed_plan_ts=%s",
            label,
            timestamp,
            len(frames),
            qpos_dict(first, dim),
            qpos_dict(last, dim),
            ("None" if last_cmd is None else qpos_distances(
                last_cmd, first, dim, ignore_indices,
            )),
            ("None" if last_consumed_plan_ts is None
             else f"{last_consumed_plan_ts:.6f}"),
        )
    elif action_type.startswith("eef"):
        logger.debug(
            "[action-spatial] %s: t0=%.6f frames=%d first_xyz=%s last_xyz=%s "
            "first_from_last_cmd=%s last_consumed_plan_ts=%s",
            label,
            timestamp,
            len(frames),
            xyz_dict(first, segments),
            xyz_dict(last, segments),
            "None" if last_cmd is None else xyz_distances(last_cmd, first, segments),
            ("None" if last_consumed_plan_ts is None
             else f"{last_consumed_plan_ts:.6f}"),
        )


def format_dense_jump_error(
    info: dict[str, Any],
    *,
    jump_threshold: float,
    rotation_threshold_rad: float | None,
    last_consumed_plan_ts: float | None,
) -> str:
    """Format a jump-check result without making execution decisions."""
    if info.get("kind") == "qpos":
        return (
            "Qpos dense interpolation jump exceeds safety limit: "
            f"dim={info.get('max_idx')} delta={info.get('metric', 0.0):.4f}rad "
            f"limit={jump_threshold:.4f}rad "
            f"target_ts={info.get('target_ts', 0.0):.6f} "
            f"cursor={info.get('cursor')} buffer_len={info.get('buffer_len')} "
            f"last_consumed_plan_ts={last_consumed_plan_ts} "
            f"deltas={info.get('deltas')} "
            f"start_joints={info.get('start_joints')} "
            f"target_joints={info.get('target_joints')}"
        )
    if info.get("kind") == "eef":
        return (
            "EEF dense interpolation jump exceeds safety limit: "
            f"part={info.get('max_name')} dist={info.get('metric', 0.0):.4f}m "
            f"limit={jump_threshold:.4f}m "
            f"position_jump={info.get('position_jump')} rotation_jump={info.get('rotation_jump')} "
            f"rotation_part={info.get('rotation_max_name')} "
            f"rotation_angle={info.get('rotation_metric', 0.0):.6f}rad "
            f"rotation_limit_rad={rotation_threshold_rad} "
            f"rotation_angles_rad={info.get('rotation_angles')} "
            f"target_ts={info.get('target_ts', 0.0):.6f} "
            f"cursor={info.get('cursor')} buffer_len={info.get('buffer_len')} "
            f"last_consumed_plan_ts={last_consumed_plan_ts} "
            f"distances={info.get('distances')} "
            f"start_xyz={info.get('start_xyz')} "
            f"target_xyz={info.get('target_xyz')} "
            f"raw_target_xyz={info.get('raw_target_xyz')} "
            f"start_to_raw_target={info.get('start_to_raw_target')} "
        )
    return f"Dense interpolation jump exceeds safety limit: {info}"


def log_action_vs_observation(logger, action, state, timestamp, step, *, dim, segments):
    """Compare the first received waypoint with the observation used for it."""
    if state is None or not segments:
        return
    frames = np.asarray(action.action, dtype=np.float64)
    if frames.ndim == 1:
        frames = frames[np.newaxis, :]
    observed = np.asarray(state, dtype=np.float64).reshape(-1)
    if frames.ndim != 2 or not len(frames) or frames.shape[-1] < dim or len(observed) < dim:
        return
    first = frames[0]
    action_timestamp = action.timestamp
    delta = None if action_timestamp is None or timestamp is None else float(action_timestamp - timestamp)
    logger.debug(
        "[action-spatial] action[0] vs last sent obs: action_plan_ts=%s "
        "last_obs_plan_ts=%s obs_step=%s ts_delta=%s action0_xyz=%s obs_xyz=%s "
        "action0_from_obs=%s",
        "None" if action_timestamp is None else f"{action_timestamp:.6f}",
        "None" if timestamp is None else f"{timestamp:.6f}",
        step,
        "None" if delta is None else f"{delta:+.6f}",
        xyz_dict(first, segments),
        xyz_dict(observed, segments),
        xyz_distances(observed, first, segments),
    )


def log_action_timing(action, max_action_age_warning_s) -> None:
    """Log original receipt timing; malformed metadata remains an error."""
    recv_ts = time.time()
    action_ts = getattr(action, "timestamp", None)
    action_kwargs = action.kwargs or {}
    obs_send_ts = action_kwargs.get("obs_send_timestamp")
    obs_step = action_kwargs.get("obs_step")
    obs_to_action_latency = (
        None if obs_send_ts is None else recv_ts - float(obs_send_ts)
    )
    logger.info(
        "[obs-to-action] latency=%s obs_step=%s",
        "None" if obs_to_action_latency is None else f"{obs_to_action_latency:.6f}s",
        obs_step,
    )
    if action_ts is not None:
        action_age_s = recv_ts - action_ts
        logger.debug(
            "[action-ts] SlaveAgent received action plan_ts=%.6f "
            "recv_ts=%.6f plan_lag=%.6fs obs_step=%s "
            "obs_send_ts=%s obs_to_action_latency=%s",
            action_ts,
            recv_ts,
            action_age_s,
            obs_step,
            "None" if obs_send_ts is None else f"{float(obs_send_ts):.6f}",
            (
                "None"
                if obs_to_action_latency is None
                else f"{obs_to_action_latency:.6f}s"
            ),
        )
        if action_age_s > max_action_age_warning_s:
            logger.debug(
                "[action-ts] stale action warning only; executing anyway: "
                "frame_ts=%.6f recv_ts=%.6f age=%.3fs threshold=%.3fs",
                action_ts,
                recv_ts,
                action_age_s,
                max_action_age_warning_s,
            )
    else:
        logger.debug(
            "[action-ts] SlaveAgent received action plan_ts=None "
            "recv_ts=%.6f obs_step=%s obs_send_ts=%s "
            "obs_to_action_latency=%s",
            recv_ts,
            obs_step,
            "None" if obs_send_ts is None else f"{float(obs_send_ts):.6f}",
            (
                "None"
                if obs_to_action_latency is None
                else f"{obs_to_action_latency:.6f}s"
            ),
        )
