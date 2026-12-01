"""Conversion between ROS2 Piper observations/actions and RWI objects."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy.spatial.transform import Rotation

from utils.message import Action, Observation


# canonical55 right-multiplies the source EEF pose by this homogeneous
# transform: Rz(-90 degrees), plus the configured TCP offset along source +z.
_EEF_TOOL_OFFSET = Rotation.from_matrix(np.asarray([
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64))

def validate_eef_calibration(
    right_base_to_left_base: np.ndarray,
    tcp_offset_m: float,
) -> tuple[np.ndarray, float]:
    """Validate explicitly supplied base calibration and TCP offset."""
    try:
        matrix = np.asarray(right_base_to_left_base, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("right_base_to_left_base must be a finite 4x4 matrix") from exc
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("right_base_to_left_base must be a finite 4x4 matrix")
    try:
        offset = float(tcp_offset_m)
    except (TypeError, ValueError) as exc:
        raise ValueError("eef_tcp_offset_m must be finite") from exc
    if not np.isfinite(offset):
        raise ValueError("eef_tcp_offset_m must be finite")
    return matrix, offset


def convert_eef_pose_frame(
    vector: np.ndarray,
    *,
    side: str,
    right_base_to_left_base: np.ndarray,
    tcp_offset_m: float,
    inverse: bool = False,
) -> np.ndarray:
    """Convert Piper native EEF pose ↔ dataset canonical55 EEF pose.

    Forward (``inverse=False``) performs, in order:
      right_base → left_base (right arm only), then right-multiplies the
      canonical ``Rz(-90°)`` tool transform and bakes ``+tcp_offset`` along
      the source pose's +z axis into xyz.

    Inverse applies the exact reverse operations for action publication.
    Gripper and any trailing channels are preserved. Base calibration and
    TCP offset must be supplied explicitly from the deployment configuration.
    """
    if side not in ("left", "right"):
        raise ValueError(f"Piper EEF side must be 'left' or 'right', got {side!r}")
    arr = np.asarray(vector)
    if arr.shape[-1] < 7:
        raise ValueError(f"Piper EEF vector must contain xyz+quaternion, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Piper EEF vector contains NaN or Inf")
    out = arr.astype(np.float64, copy=True)
    tail = out[..., 7:]
    R_tool = _EEF_TOOL_OFFSET.as_matrix()
    T_rb, tcp_offset_m = validate_eef_calibration(
        right_base_to_left_base, tcp_offset_m,
    )
    R_b = T_rb[:3, :3]
    t_b = T_rb[:3, 3]
    xyz = out[..., :3]
    q = out[..., 3:7]
    qnorm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(qnorm < 1e-8):
        raise ValueError("Piper EEF quaternion has zero norm")
    R = Rotation.from_quat(q / qnorm).as_matrix()
    z = np.asarray([0.0, 0.0, float(tcp_offset_m)], dtype=np.float64)

    if not inverse:
        if side == "right":
            xyz = np.einsum("ij,...j->...i", R_b, xyz) + t_b
            R = np.einsum("ij,...jk->...ik", R_b, R)
        xyz = xyz + np.einsum("...ij,j->...i", R, z)
        R = np.einsum("...ij,jk->...ik", R, R_tool)
    else:
        R = np.einsum("...ij,jk->...ik", R, R_tool.T)
        xyz = xyz - np.einsum("...ij,j->...i", R, z)
        if side == "right":
            xyz = np.einsum("ij,...j->...i", R_b.T, xyz - t_b)
            R = np.einsum("ij,...jk->...ik", R_b.T, R)

    result = np.concatenate(
        [Rotation.from_matrix(R).as_quat(), tail], axis=-1
    )
    result = np.concatenate([xyz, result], axis=-1)
    return result.astype(arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64, copy=False)


def normalize_eef_action(vector: np.ndarray) -> np.ndarray:
    """Validate one 8D EEF action and normalize its xyzw quaternion."""
    values = np.array(vector, dtype=np.float64, copy=True).reshape(-1)
    if values.size != 8 or not np.all(np.isfinite(values)):
        raise ValueError("Piper EEF action must contain eight finite values per arm")
    quat_norm = float(np.linalg.norm(values[3:7]))
    if quat_norm < 1e-8:
        raise ValueError("Piper EEF quaternion has zero norm")
    values[3:7] /= quat_norm
    return values


class ObservationWrapper:
    @staticmethod
    def wrap(
        raw: Dict[str, Any], action_type: str = "qpos", *, allow_partial: bool = False,
    ) -> Observation:
        """Wrap ROS state using metres for grippers and radians for joints."""
        if action_type not in ("qpos", "eef"):
            raise ValueError(f"Unsupported Piper action_type: {action_type!r}")
        raw_qpos = raw.get("qpos")
        qpos = None if raw_qpos is None else np.asarray(raw_qpos, dtype=np.float32).reshape(-1)
        if qpos is None:
            if not allow_partial:
                raise ValueError("Piper qpos observation is unavailable")
        elif qpos.size != 14 or not np.all(np.isfinite(qpos)):
            raise ValueError("Piper qpos observation must contain 14 finite values")
        raw_eef = raw.get("eef")
        eef = None if raw_eef is None else np.asarray(raw_eef, dtype=np.float32).reshape(-1)
        if eef is not None and (eef.size != 16 or not np.all(np.isfinite(eef))):
            raise ValueError("Piper EEF observation must contain 16 finite values")
        if action_type == "eef" and eef is None:
            raise ValueError("Piper EEF observation is unavailable")
        state = eef if action_type == "eef" else qpos
        obs = Observation(
            images=dict(raw.get("images", {})),
            state=None if state is None else state.copy(),
            joint_state=None if qpos is None else qpos.copy(),
            timestamp=raw.get("timestamp"),
        )
        obs.eef_state = None if eef is None else eef.copy()
        return obs


class ActionWrapper:
    @staticmethod
    def wrap(action: Action, action_type: str = "qpos") -> Dict[str, np.ndarray]:
        """Validate and split actions with grippers in metres and joints in radians."""
        if action_type not in ("qpos", "eef"):
            raise ValueError(f"Unsupported Piper action_type: {action_type!r}")
        vec = np.asarray(action.action, dtype=np.float64).reshape(-1)
        expected = 14 if action_type == "qpos" else 16
        per_arm = expected // 2
        if vec.size != expected:
            raise ValueError(
                f"Piper {action_type} action must have {expected} values, got {vec.size}"
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Piper {action_type} action contains NaN or Inf")
        return {
            "left": vec[:per_arm].copy(),
            "right": vec[per_arm:].copy(),
        }
