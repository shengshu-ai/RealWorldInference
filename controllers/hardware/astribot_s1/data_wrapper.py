"""Astribot S1 EEF tool-frame conversion and action dimensions."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# --- EEF tool-frame remap (configured per robot) -----------------------------
# Redefine the EEF *tool frame* so its axes become:
#     Z = fingertip pointing direction
#     X = right side of the gripper plane
#     Y = downward normal of the gripper plane
#
# The Astribot native EEF tool frame (as reported by
# ``get_current_cartesian_pose(frame="chassis")``) has axes:
#     X_native = left,  Y_native = backward,  Z_native = up
# Verified two ways: a read-only probe on the real robot (``tool_frame_probe.py``)
# and the robot URDF, whose ``astribot_arm_*_ee_joint`` is ``rpy="0 0 0"
# xyz="0 -0.15 0"`` off the tool link — i.e. the EEF origin is pushed out along
# -Y_native, so -Y_native IS the physical fingertip direction.
#
# Both are the gripper's own tool frame, so the mapping is a fixed *tool-frame
# offset* applied by RIGHT-multiplying each gripper quaternion:
#     q_target = q_native ∘ q_offset
# where q_offset re-expresses the target axes in native-frame coordinates:
#     X_target(right)            = -X_native(left)
#     Y_target(down)             = -Z_native(up)
#     Z_target(forward/fingertip)= -Y_native(back)
# giving the rotation matrix (columns = target axes in native coords):
#
# This matches the training data exactly: the ss-embodied-data ``__canonical55__``
# layout applies this same 3x3 block (as the rotation part of a 4x4 homogeneous
# transform) to its ``eef_left`` / ``eef_right`` / ``eef_torso`` slots, also by
# right-multiply and also leaving xyz translation untouched.
_EEF_TOOL_OFFSET_MAT = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# 25D robot-side layout: torso(0:7) head(7:9) armL(9:16) gripL(16:17)
# armR(17:24) gripR(24:25). The EEF quaternions (xyzw) live here.
# torso is included to match the training data, which transforms eef_torso too.
_EEF_QUAT_SEGMENTS_25D = [(3, 7), (12, 16), (20, 24)]
# 22D mixed layout: torso_qpos(0:4) head(4:6) armL(6:13) gripL(13)
# armR(14:21) gripR(21). Only arm quaternions are Cartesian.
_EEF_QUAT_SEGMENTS_MIXED_22D = [(9, 13), (17, 21)]


class EefFrameRemapper:
    """Redefine the EEF tool frame to Z=fingertip / X=right / Y=down-normal.

    In the 25D layout, torso/arm_left/arm_right quaternions are remapped. In
    the mixed 22D layout, only arm quaternions are remapped because torso is
    represented as qpos. Translation, head, gripper and qpos channels are left
    untouched.
    This is a tool-frame redefinition (right-multiply), NOT a reference-frame
    change — which is why translation stays as-is. Scope matches the training
    data's ``__canonical55__`` transform (eef_left/eef_right/eef_torso).

    Both directions accept a 22D/25D vector or a matching batched array.
    """

    _R = Rotation.from_matrix(_EEF_TOOL_OFFSET_MAT)

    @classmethod
    def _remap(cls, vec: np.ndarray, rot: Rotation) -> np.ndarray:
        arr = np.asarray(vec)
        if arr.ndim == 0:
            raise ValueError("EEF frame remapping expects at least one dimension")
        if arr.shape[-1] == 25:
            quat_segments = _EEF_QUAT_SEGMENTS_25D
        elif arr.shape[-1] == 22:
            quat_segments = _EEF_QUAT_SEGMENTS_MIXED_22D
        else:
            raise ValueError(
                f"EEF frame remapping expects last dimension 22 or 25, "
                f"got {arr.shape}"
            )
        out = arr.astype(np.float64, copy=True)
        for start, end in quat_segments:
            seg = out[..., start:end]
            q = seg.reshape(-1, 4)  # xyzw
            # Right-multiply: q_new = q_native ∘ offset (tool-frame redefinition).
            q_new = (Rotation.from_quat(q) * rot).as_quat()
            out[..., start:end] = q_new.reshape(seg.shape)
        return out.astype(arr.dtype, copy=False)

    @classmethod
    def forward(cls, vec: np.ndarray) -> np.ndarray:
        return cls._remap(vec, cls._R)

    @classmethod
    def inverse(cls, vec: np.ndarray) -> np.ndarray:
        return cls._remap(vec, cls._R.inv())

ROBOT_EEF_DIM = 25
MIXED_EEF_DIM = 22
QPOS_DIM = 22  # torso(4)+head(2)+arm_l(7)+grip_l(1)+arm_r(7)+grip_r(1)
URDF_DIM = 20  # torso(4)+head(2)+arm_l(7)+arm_r(7) — no grippers in URDF

EEF_TORSO_CARTESIAN = "cartesian"
EEF_TORSO_QPOS = "qpos"
SUPPORTED_EEF_TORSO_MODES = {EEF_TORSO_CARTESIAN, EEF_TORSO_QPOS}
