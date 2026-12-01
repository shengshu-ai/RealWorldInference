"""Conversion between RoboTwin observation dicts and RWI messages."""

from __future__ import annotations

import numpy as np

from utils.message import Action, Observation


_OPENGL_CAMERA_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
# Fixed rotation from RoboTwin's end-effector (link-6) axes to OpenCV-style
# gripper axes: right-multiplying a RoboTwin EEF rotation by this matrix gives
# the pose expressed in the axes used by the EEF observation/action contract.
_EEF_TO_OPENCV = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


class ObservationWrapper:
    @staticmethod
    def wrap(raw_obs: dict, action_type: str = "qpos") -> Observation:
        """Convert a RoboTwin ``get_obs()`` dict to an Observation.

        ``raw_obs`` contains:
            observation/head_camera/rgb: (H, W, 3) uint8
            observation/head_camera/cam2world_gl: (4, 4), required for eef
            observation/{left,right}_camera/rgb: optional wrist views
            joint_action/vector: (14,) qpos
            endpose/{left,right}_endpose: (7,) [x, y, z, qw, qx, qy, qz]
            endpose/{left,right}_gripper: float

        The returned Observation has ``instruction=None``; the controller
        fills it in.
        """
        obs_dict = raw_obs["observation"]
        images = {"cam_high": obs_dict["head_camera"]["rgb"]}
        if "left_camera" in obs_dict:
            images["cam_left_wrist"] = obs_dict["left_camera"]["rgb"]
        if "right_camera" in obs_dict:
            images["cam_right_wrist"] = obs_dict["right_camera"]["rgb"]

        if action_type == "qpos":
            state = np.array(raw_obs["joint_action"]["vector"], dtype=np.float32)
        else:
            state = _get_ee_state(raw_obs)

        kwargs = {}
        if action_type == "eef":
            kwargs["camera_extrinsic"] = _get_head_camera_extrinsic(raw_obs)

        return Observation(images=images, state=state, **kwargs)


class ActionWrapper:
    @staticmethod
    def unwrap(action: Action, action_type: str = "qpos") -> np.ndarray:
        """Convert one action row to the array passed to ``take_action()``.

        EEF actions arrive as ``[xyz, quat xyzw, gripper] x 2`` in OpenCV
        axes and are returned in RoboTwin link-6 axes with wxyz quaternions.
        """
        a = np.asarray(action.action, dtype=np.float64)
        if action_type == "eef":
            a = np.concatenate(
                [
                    _opencv_eef_to_robotwin(a[:8]),
                    _opencv_eef_to_robotwin(a[8:16]),
                ]
            )
        return a


def _convert_eef_axes(
    value: np.ndarray,
    *,
    input_rot: str,
    output_rot: str,
    axis_rotation: np.ndarray,
) -> np.ndarray:
    """Right-multiply one EEF pose by a fixed axis rotation."""
    # Imported here so the qpos path does not require scipy.
    from utils.action_components import _mat_to_rot, _rot_to_mat

    value = np.asarray(value)
    if value.shape[-1] < 7:
        raise ValueError(
            "EEF value must contain xyz and a quaternion, got shape "
            f"{value.shape}"
        )
    rotation = _rot_to_mat(value[..., 3:7], input_rot)
    rotation = np.matmul(rotation, axis_rotation)
    output_quaternion = _mat_to_rot(rotation, output_rot).astype(
        value.dtype,
        copy=False,
    )
    return np.concatenate(
        [value[..., :3], output_quaternion, value[..., 7:]],
        axis=-1,
    )


def _robotwin_eef_to_opencv(value: np.ndarray) -> np.ndarray:
    """Convert RoboTwin link-6 axes/wxyz into OpenCV axes/xyzw."""
    return _convert_eef_axes(
        value,
        input_rot="wxyz",
        output_rot="xyzw",
        axis_rotation=_EEF_TO_OPENCV,
    )


def _opencv_eef_to_robotwin(value: np.ndarray) -> np.ndarray:
    """Convert OpenCV axes/xyzw into RoboTwin link-6 axes/wxyz."""
    return _convert_eef_axes(
        value,
        input_rot="xyzw",
        output_rot="wxyz",
        axis_rotation=_EEF_TO_OPENCV.T,
    )


def _get_ee_state(raw_obs: dict) -> np.ndarray:
    """Extract OpenCV-axis EEF state as [xyz, xyzw, grip] per arm.

    RoboTwin endpose is [x, y, z, qw, qx, qy, qz] (wxyz from transforms3d).
    The pose is right-multiplied by ``_EEF_TO_OPENCV`` so observations use
    the same physical axes as EEF actions.
    """
    endpose = raw_obs["endpose"]
    left_eef = np.concatenate(
        [
            np.asarray(endpose["left_endpose"], dtype=np.float32),
            np.asarray([endpose["left_gripper"]], dtype=np.float32),
        ]
    )
    right_eef = np.concatenate(
        [
            np.asarray(endpose["right_endpose"], dtype=np.float32),
            np.asarray([endpose["right_gripper"]], dtype=np.float32),
        ]
    )
    return np.concatenate(
        [
            _robotwin_eef_to_opencv(left_eef),
            _robotwin_eef_to_opencv(right_eef),
        ]
    )


def _get_head_camera_extrinsic(raw_obs: dict) -> np.ndarray:
    """Return T_world_camera with OpenCV optical axes (x right, y down, z forward)."""
    head_camera = raw_obs["observation"]["head_camera"]
    if "cam2world_gl" not in head_camera:
        raise KeyError(
            "RoboTwin EEF inference requires observation/head_camera/cam2world_gl"
        )
    cam2world_gl = np.asarray(head_camera["cam2world_gl"], dtype=np.float32)
    if cam2world_gl.shape != (4, 4):
        raise ValueError(
            "observation/head_camera/cam2world_gl must have shape (4, 4), "
            f"got {cam2world_gl.shape}"
        )
    return cam2world_gl @ _OPENGL_CAMERA_TO_OPENCV
