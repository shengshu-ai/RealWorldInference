"""
Astribot S1 controller for RealWorldInference.

Uses per-step ``publish_action`` for action execution.
Every qpos-bearing command is clamped against the configured robot limits
immediately before it reaches the SDK.

Supported action modes:
  - qpos (22D): torso(4)+head(2)+armL(7)+gripL(1)+armR(7)+gripR(1)

SDK data conventions:
  - Joint positions in **radians**.
  - Camera images arrive as **BGR uint8** via ROS callback; we convert
    to RGB for the RWI pipeline.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from controllers.hardware.controller import HardwareRobot
from controllers.hardware.qpos_safety import QposClampResult, QposSafetyGuard
from utils.logging_utils import setup_logger
from utils.message import Action, Observation
from utils.interpolation import EefInterpolation
from .data_wrapper import (
    EEF_TORSO_CARTESIAN,
    EEF_TORSO_QPOS,
    MIXED_EEF_DIM,
    QPOS_DIM,
    ROBOT_EEF_DIM,
    EefFrameRemapper,
    SUPPORTED_EEF_TORSO_MODES,
)
from controllers.hardware.astribot_s1 import reset

logger = setup_logger("AstribotS1Controller")

_EEF_QUAT_SEGMENTS_25D = [(3, 4), (12, 4), (20, 4)]


def _stamp_to_sec(stamp: Any) -> Optional[float]:
    """Convert common ROS stamp objects to seconds."""
    if stamp is None:
        return None
    if hasattr(stamp, "to_sec"):
        return float(stamp.to_sec())
    if isinstance(stamp, (int, float)):
        return float(stamp)

    sec = getattr(stamp, "sec", getattr(stamp, "secs", None))
    nsec = getattr(
        stamp,
        "nanosec",
        getattr(stamp, "nsec", getattr(stamp, "nsecs", None)),
    )
    if sec is None:
        return None
    return float(sec) + float(nsec or 0) * 1e-9


def _msg_stamp_to_sec(msg: Any) -> Optional[float]:
    """Extract a ROS timestamp from an image message-like object."""
    header = getattr(msg, "header", None)
    ts = _stamp_to_sec(getattr(header, "stamp", None))
    if ts is not None:
        return ts

    for attr in ("timestamp", "time_stamp", "stamp"):
        ts = _stamp_to_sec(getattr(msg, attr, None))
        if ts is not None:
            return ts
    return None


class AstribotS1Robot(HardwareRobot):
    """Astribot S1 controller supporting per-step and waypoint execution."""

    def __init__(self, config: Dict[str, Any], in_collect: bool = False):
        super().__init__(config, in_collect)
        self.num_joints = QPOS_DIM
        self.img_w = config.get("image_width", 640)
        self.img_h = config.get("image_height", 480)
        # ``or`` (not dict.get default): agent may pass cameras=None from schema.
        self.cameras: List[str] = list(config.get("cameras") or ["head_camera"])
        self.use_cam_torso: bool = bool(config.get("use_cam_torso", False))
        if self.use_cam_torso and "torso_camera" not in self.cameras:
            self.cameras = list(self.cameras) + ["torso_camera"]
        self.debug_sim = config.get("debug_sim", False)
        self._freq = float(config.get("control_freq", 250.0))
        self._eef_torso_mode = str(
            config.get("eef_torso_mode", EEF_TORSO_CARTESIAN)
        ).lower()
        if self._eef_torso_mode not in SUPPORTED_EEF_TORSO_MODES:
            raise ValueError(
                f"Unsupported eef_torso_mode={self._eef_torso_mode!r}; "
                f"expected one of {sorted(SUPPORTED_EEF_TORSO_MODES)}"
            )
        self._eef_action_dim = (
            MIXED_EEF_DIM
            if self._eef_torso_mode == EEF_TORSO_QPOS
            else ROBOT_EEF_DIM
        )
        configured_dim = (config.get("layout", {}) or {}).get("dim")
        if (
            self.action_type == "eef"
            and configured_dim is not None
            and int(configured_dim) != self._eef_action_dim
        ):
            raise ValueError(
                f"EEF layout dim {configured_dim} does not match "
                f"eef_torso_mode={self._eef_torso_mode!r} "
                f"(expected {self._eef_action_dim})"
            )

        if (
            self.action_type == "qpos"
            and configured_dim is not None
            and int(configured_dim) != QPOS_DIM
        ):
            raise ValueError(
                f"Qpos layout dim {configured_dim} does not match "
                f"the supported Astribot layout (expected {QPOS_DIM})"
            )

        # Apply torso Y normalization to the supported Cartesian 25D layout.
        self._normalize_torso_y = False
        if (
            self.action_type == "eef"
            and self._eef_torso_mode == EEF_TORSO_CARTESIAN
            and configured_dim is not None and int(configured_dim) == 25
        ):
            xyz_segments = []
            for item in (config.get("layout") or {}).get("xyz_segments") or []:
                if isinstance(item, dict):
                    start, length = item["start"], item.get("length", 4)
                elif len(item) == 3 and isinstance(item[0], str):
                    _, start, end = item
                    length = int(end) - int(start)
                else:
                    start, length = item
                xyz_segments.append((int(start), int(length)))
            self._normalize_torso_y = xyz_segments == [(0, 3), (9, 3), (17, 3)]

        # Resolve action-space fields once; qpos indices refer to the SDK's
        # 22D joint-limit layout. Grippers are joint-valued, while ignored
        # fields occupy the policy layout but are not sent to the SDK.
        from controllers.hardware.action_layout import validate_action_layout
        from .profile import SUPPORTED_ACTION_LAYOUTS

        self.action_contract_dim = validate_action_layout({**config, "type": "astribot_s1"})
        parts = config.get("action_parts")
        if parts is not None:
            parts = [(p["name"], p["mode"], p["dim"]) for p in parts]
        elif self.action_type in ("eef", "qpos"):
            parts = next(
                layout for kind, torso, layout in SUPPORTED_ACTION_LAYOUTS
                if kind == self.action_type
                and (torso is None or torso == self._eef_torso_mode)
            )
        else:
            raise ValueError(f"Unsupported action_type={self.action_type!r}")
        joint_slices = {"torso": (0, 4), "head": (4, 2),
                        "left_arm": (6, 7), "left_gripper": (13, 1),
                        "right_arm": (14, 7), "right_gripper": (21, 1)}
        self._action_qpos_indices = []
        self._action_joint_indices = []
        offset = 0
        for name, mode, dim in parts:
            # Preserve qpos-mode head clamping even though SDK head follows.
            if mode in ("qpos", "gripper") or (
                self.action_type == "qpos" and name == "head" and mode == "ignored"
            ):
                joint_start, joint_dim = joint_slices[name]
                if dim != joint_dim:
                    raise ValueError(f"Invalid joint dimension for {name}: {dim}")
                self._action_qpos_indices.extend(range(offset, offset + dim))
                self._action_joint_indices.extend(range(joint_start, joint_start + dim))
            elif mode not in ("eef", "ignored"):
                raise ValueError(f"Unsupported action mode: {mode!r}")
            offset += dim
        self._action_dimension = offset
        if self._action_dimension != (self._eef_action_dim if self.action_type == "eef" else QPOS_DIM):
            raise ValueError(f"Unsupported action dimension: {self._action_dimension}")

        # The native tool axes point left (X), backward (Y), and up (Z).
        # The Astribot EEF profile enables the training convention: X points
        # right in the gripper plane, Y along its downward normal, and Z toward
        # the fingertips. Right-multiply the torso and arm quaternions by the
        # fixed tool offset for observations and invert it for outgoing actions.
        # This matches the __canonical55__ EEF fields and preserves XYZ positions.
        self._eef_frame_remap = bool(config.get("eef_frame_remap", False))
        # Enable this for opposing gripper conventions. Policy values 0..100
        # map to SDK values 100..0, with the inverse mapping on observations.
        self._invert_gripper = bool(config.get("invert_gripper", False))
        # Outgoing EEF commands only; thresholds use SDK closure units.
        self._gripper_full_close_thresholds = tuple(
            self._parse_gripper_full_close_threshold(config, side)
            for side in ("left", "right")
        )

        camera_map = config.get("camera_map")
        if not isinstance(camera_map, dict):
            raise ValueError("camera_map must map configured cameras to SDK names")
        self._camera_map: Dict[str, str] = {}
        for camera in self.cameras:
            sdk_name = camera_map.get(camera)
            if not isinstance(sdk_name, str) or not sdk_name.strip():
                raise ValueError(f"camera_map.{camera} must be a non-empty SDK name")
            self._camera_map[camera] = sdk_name

        self._robot = None
        self._started = False
        self._step = 0
        self.on_cartesian_command: Optional[Callable[..., None]] = None
        self._head_cartesian_pose_cache = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            dtype=np.float64,
        )

        # Dummy-mode internal state
        self._sim_qpos = np.zeros(self.num_joints, dtype=np.float64)

        # Camera image buffers (filled by SDK callbacks in real mode)
        self._img_lock = threading.Lock()
        self._img_buf: Dict[str, np.ndarray] = {}
        self._img_ts_buf: Dict[str, float] = {}
        self._last_camera_frame_ts: Dict[str, float] = {}
        self._camera_arrival_ts: Dict[str, float] = {}
        self._camera_stale_warn_ts: Dict[str, float] = {}
        self._camera_subscriptions: List[Any] = []
        self._camera_missing_warn_last_ts = 0.0
        self._head_camera_key = config.get("head_camera_key", "head_camera")
        self._camera_frame_gap_warn_s = float(
            config.get("camera_frame_gap_warning_threshold", 0.09)
        )
        self._camera_sync_warn_s = float(
            config.get("camera_sync_warning_threshold", 0.09)
        )

        observation_cfg = config.get("observation", {}) or {}
        self._observation_sample_hz = float(observation_cfg.get("sample_hz", 10.0))
        if not np.isfinite(self._observation_sample_hz) or self._observation_sample_hz <= 0:
            raise ValueError("observation.sample_hz must be finite and positive")
        self._observation_state_lock = threading.Lock()
        self._observation_read_lock = threading.Lock()
        self._observation_state_cache: Optional[Dict[str, Any]] = None
        self._observation_seq = 0
        self._observation_stop = threading.Event()
        self._observation_thread: Optional[threading.Thread] = None

        # Safety limits come from the controller configuration.
        qpos_limits_cfg = config.get("qpos_limits", {}) or {}
        self._qpos_safety: Optional[QposSafetyGuard] = None
        if bool(qpos_limits_cfg.get("enabled", False)):
            configured_qpos_dim = int(qpos_limits_cfg.get("dim", QPOS_DIM))
            if configured_qpos_dim != QPOS_DIM:
                raise ValueError(
                    f"qpos_limits.dim={configured_qpos_dim} does not match "
                    f"Astribot qpos dim {QPOS_DIM}"
                )
            self._qpos_safety = QposSafetyGuard.from_config(
                qpos_limits_cfg,
                expected_dim=QPOS_DIM,
            )
        self._qpos_limit_last_log_ts: Dict[Tuple[str, int], float] = {}
        self._qpos_clamp_counts = np.zeros(QPOS_DIM, dtype=np.int64)

        logger.info(
            "AstribotS1Controller init: joints=%d cameras=%s "
            "debug_sim=%s action_type=%s freq=%.0f head_camera=%s frame_gap_warn=%.3fs "
            "camera_sync_warn=%.3fs observation_sample_hz=%.1f "
            "eef_frame_remap=%s eef_torso_mode=%s eef_dim=%d qpos_limits=%s",
            self.num_joints, self.cameras, self.debug_sim, self.action_type,
            self._freq,
            self._head_camera_key, self._camera_frame_gap_warn_s,
            self._camera_sync_warn_s, self._observation_sample_hz,
            self._eef_frame_remap,
            self._eef_torso_mode, self._eef_action_dim,
            self._qpos_safety is not None,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        if not self.debug_sim:
            self._ensure_sdk_initialized()
        self._start_observation_sampler()
        self._started = True
        logger.info("AstribotS1Controller started")

    def stop(self):
        self._stop_observation_sampler()
        self._started = False
        logger.info("AstribotS1Controller stopped")

    def chassis_control_unavailable(self) -> Optional[str]:
        """Inspect the existing SDK only; never acquire control as a side effect."""
        if not self._started:
            return "Controller has not started"
        if self.debug_sim:
            return None
        if self._robot is None:
            return "SDK is not initialized"
        if not self._robot.astribot_interface.have_control_rights:
            return "Agent no longer owns SDK control rights"
        if self._robot.chassis_dof != 3:
            return "Chassis keyboard requires the S1 three-axis chassis"
        return None

    def set_chassis_velocity(self, velocity) -> None:
        """Send chassis-only [vx, vy, yaw_rate] using the agent's SDK owner."""
        values = np.asarray(velocity, dtype=np.float64)
        if values.shape != (3,) or not np.all(np.isfinite(values)):
            raise ValueError("Chassis velocity must be three finite values")
        if np.linalg.norm(values[:2]) > 0.1 + 1e-9 or abs(values[2]) > np.deg2rad(6) + 1e-9:
            raise ValueError("Chassis velocity exceeds keyboard limits")
        unavailable = self.chassis_control_unavailable()
        if unavailable:
            raise RuntimeError(unavailable)
        if self.debug_sim:
            return
        self._robot.set_joints_velocity([self._robot.chassis_name], [values.tolist()])
        # The SDK decorator silently skips writes after ownership is lost.
        if not self._robot.astribot_interface.have_control_rights:
            raise RuntimeError("SDK control rights lost during chassis command")

    def reset(self):
        if self.debug_sim:
            self._sim_qpos[:] = 0.0
            self._step = 0
            logger.info("AstribotS1Controller reset (sim)")
            return
        self._ensure_sdk_initialized()
        self._robot.move_to_home()
        logger.info("AstribotS1Controller reset (move_to_home)")

    def normalize_action(self, action: Action) -> Action:
        """Zero torso Y for Cartesian 25D actions prepared by the executor."""
        if not self._normalize_torso_y:
            return action
        frames = np.array(action.action, copy=True)
        if frames.ndim not in (1, 2) or frames.shape[-1] != 25:
            raise ValueError("Astribot EEF action must have shape [25] or [N, 25]")
        frames[..., 1] = 0
        action.action = frames
        return action

    @property
    def supports_trajectory_reset(self) -> bool:
        """The configured 25D Cartesian EEF layout supports trajectory reset."""
        return (
            self.action_type == "eef"
            and self._eef_torso_mode == EEF_TORSO_CARTESIAN
            and self._eef_action_dim == ROBOT_EEF_DIM
        )

    def build_reset_trajectory(
        self,
        num_waypoints: int = 30,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build a policy-frame EEF trajectory to the configured reset pose.

        This method only reads robot state and constructs waypoints. Execution
        remains the executor's responsibility.
        """
        if num_waypoints <= 0:
            raise ValueError("num_waypoints must be positive")

        if self._eef_torso_mode != EEF_TORSO_CARTESIAN:
            raise RuntimeError("Reset trajectory is unavailable in torso-qpos mode")
        if not self.supports_trajectory_reset:
            raise RuntimeError("Reset trajectory requires the 25D Cartesian EEF layout")
        current = self._read_eef_state_from_sdk()
        if current is None:
            raise RuntimeError("Current Astribot S1 EEF state is unavailable")
        current = np.asarray(current, dtype=np.float64).reshape(-1)
        if current.shape != (ROBOT_EEF_DIM,):
            raise ValueError(
                f"Current EEF state must have shape ({ROBOT_EEF_DIM},), "
                f"got {current.shape}"
            )
        if not np.all(np.isfinite(current)):
            raise ValueError("Current EEF state contains NaN/Inf")

        target = self._build_reset_target_25d()
        interpolator = EefInterpolation(
            publish_rate=num_waypoints,
            action_rate=1,
            quat_segments=_EEF_QUAT_SEGMENTS_25D,
        )
        trajectory = interpolator.interpolate(
            current,
            target,
            end_velocity=np.zeros_like(current),
            num_steps=num_waypoints,
        )
        trajectory = np.asarray(trajectory, dtype=np.float64)
        trajectory[-1] = target
        return current.copy(), trajectory

    def _build_reset_target_25d(self) -> np.ndarray:
        """Convert the SDK-native reset target to the observation policy frame."""
        target = reset.get_reset_target(self.config)
        if self._eef_frame_remap:
            target = EefFrameRemapper.forward(target)
        target = self._invert_eef_grippers(target)
        for start, length in _EEF_QUAT_SEGMENTS_25D:
            quat = target[start:start + length]
            norm = float(np.linalg.norm(quat))
            if norm <= 1e-12:
                raise ValueError(f"Reset target has invalid quaternion at index {start}")
            target[start:start + length] = quat / norm
        return target

    # ------------------------------------------------------------------
    # Shared observation state sampling
    # ------------------------------------------------------------------

    def _sample_and_cache_robot_state(self) -> Dict[str, Any]:
        """Read one robot state and publish it to the shared cache."""
        with self._observation_read_lock:
            if self.debug_sim:
                qpos = self._sim_qpos.copy()
            else:
                self._ensure_sdk_initialized()
                qpos = self._read_qpos_from_sdk()
            joints = np.asarray(qpos, dtype=np.float32).copy()
            eef = None
            if not self.debug_sim and self.action_type == "eef":
                value = self._read_eef_state_from_sdk(qpos)
                if value is not None:
                    eef = np.asarray(value, dtype=np.float32).copy()
            sample = {
                "joint_state": joints,
                "eef_state": eef,
                "wall_ts": time.time(),
                "mono_ns": time.monotonic_ns(),
            }
            with self._observation_state_lock:
                self._observation_seq += 1
                sample["seq"] = self._observation_seq
                self._observation_state_cache = sample
            return sample

    def _start_observation_sampler(self) -> None:
        thread = self._observation_thread
        if thread is not None and thread.is_alive():
            if self._observation_stop.is_set():
                raise RuntimeError("Previous observation sampler has not stopped")
            return
        self._observation_stop.clear()
        with self._observation_state_lock:
            self._observation_state_cache = None
            self._observation_seq = 0
        self._observation_thread = threading.Thread(
            target=self._observation_sampling_loop,
            name="s1-observation-sampler",
            daemon=True,
        )
        self._observation_thread.start()

    def _stop_observation_sampler(self) -> None:
        self._observation_stop.set()
        thread = self._observation_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        if thread is not None and thread.is_alive():
            logger.warning("Observation sampler did not stop within one second")
        else:
            self._observation_thread = None

    def _observation_sampling_loop(self) -> None:
        period = 1.0 / self._observation_sample_hz
        while not self._observation_stop.is_set():
            started = time.monotonic()
            try:
                self._sample_and_cache_robot_state()
            except Exception as exc:
                logger.warning("Observation state sample failed: %s", exc)
            delay = max(0.0, period - (time.monotonic() - started))
            self._observation_stop.wait(delay)

    def get_observation(
        self, *, require_cameras: bool = True
    ) -> Optional[Observation]:
        """Read an observation for inference or from the cached state for recording.

        Inference refreshes the SDK state synchronously and requires all cameras.
        Recording reads cached state and the available camera frames.
        EEF mode requires EEF state for both inference and recording.
        Timestamps on the returned object describe local sensor acquisition and
        are not added to the model-facing Observation kwargs.
        """
        camera_data = (
            self._get_cached_camera_images()
            if require_cameras
            else self._get_cached_camera_images(require_complete=False)
        )
        if require_cameras:
            sample = self._sample_and_cache_robot_state()
        else:
            with self._observation_state_lock:
                sample = self._observation_state_cache
        qpos = None if sample is None else sample["joint_state"].copy()
        eef = None if sample is None else sample["eef_state"]
        if eef is not None:
            eef = eef.copy()
        if self.action_type == "eef" and eef is None:
            raise ValueError("Astribot EEF observation is unavailable")
        # Missing cameras must not hide a missing required EEF state.
        if camera_data is None or (sample is None and require_cameras):
            return None
        images, image_timestamps = camera_data
        state = eef if self.action_type == "eef" else qpos
        obs = Observation(
            images=images,
            state=state,
            joint_state=qpos,
            timestamp=image_timestamps.get(self._head_camera_key, time.time()),
        )
        obs.eef_state = eef
        obs.image_timestamps = dict(image_timestamps)
        obs.state_wall_ts = None if sample is None else sample["wall_ts"]
        obs.state_mono_ns = None if sample is None else sample["mono_ns"]
        obs.state_seq = None if sample is None else sample["seq"]
        return obs

    # ------------------------------------------------------------------
    # Action — single-frame SDK publishing
    # ------------------------------------------------------------------

    def publish_action(self, action: Action):
        """Send a single-frame action via the SDK.

        Routes by ``self.action_type`` set from config:
          - "qpos": 22D joint positions → ``set_joints_position``
          - "eef": legacy 25D or mixed 22D → ``set_different_type_command``

        The SDK's default ``control_way="filter"`` provides internal
        interpolation and smoothing; executor-side filtering is configured
        separately.
        """
        value = self._validate_and_clamp_action(action.action)
        validated = Action(value, timestamp=action.timestamp, **(action.kwargs or {}))
        if self.action_type == "eef":
            return self._publish_eef_action(validated)
        return self._publish_qpos_action(validated)

    def _publish_qpos_action(self, action: Action):
        q = np.asarray(action.action, dtype=np.float64).ravel()

        if self.debug_sim:
            self._sim_qpos[:self.num_joints] = q[:self.num_joints]
            self._step += 1
            return

        self._ensure_sdk_initialized()
        r = self._robot
        names = [
            r.torso_name,
            # r.head_name,
            r.arm_left_name, r.effector_names[0],
            r.arm_right_name, r.effector_names[1],
        ]
        commands = [
            q[0:4].tolist(),
            # q[4:6].tolist(),
            q[6:13].tolist(),
            q[13:14].tolist(),
            q[14:21].tolist(),
            q[21:22].tolist(),
        ]
        r.set_joints_position(names, commands, control_way="direct", use_wbc=True)

    # ------------------------------------------------------------------
    # Action — per-step EEF publish
    # ------------------------------------------------------------------

    def _publish_eef_action(self, action: Action):
        """Publish legacy 25D or torso-qpos 22D mixed EEF action."""
        v = np.asarray(action.action, dtype=np.float64).ravel()
        control_source = (action.kwargs or {}).get("control_source")
        v = self._invert_eef_grippers(v, control_source=control_source)
        v = self._apply_eef_gripper_full_close(v)

        if self.debug_sim:
            self._step += 1
            return

        # policy tool frame (fingertip-Z) → SDK native tool frame, EEF quats only.
        if self._eef_frame_remap:
            v = EefFrameRemapper.inverse(v)

        self._ensure_sdk_initialized()
        r = self._robot
        if self._eef_torso_mode == EEF_TORSO_QPOS:
            fk_result = r.get_forward_kinematics(
                [r.torso_name],
                [v[0:4].tolist()],
            )
            if isinstance(fk_result, dict):
                torso_pose = np.asarray(
                    fk_result[r.torso_name],
                    dtype=np.float64,
                ).reshape(-1)
            else:
                torso_pose = np.asarray(fk_result[0], dtype=np.float64).reshape(-1)
            if (
                torso_pose.shape != (7,)
                or not np.all(np.isfinite(torso_pose))
                or np.linalg.norm(torso_pose[3:7]) < 1e-8
            ):
                raise ValueError(
                    f"Invalid torso FK pose for qpos {v[0:4].tolist()}: "
                    f"{torso_pose.tolist()}"
                )

            names = [
                r.torso_name,
                r.arm_left_name,
                r.arm_right_name,
                r.effector_names[0],
                r.effector_names[1],
            ]
            types = ["cartesian", "cartesian", "cartesian", "joints", "joints"]
            commands = [
                torso_pose.tolist(),
                v[6:13].tolist(),
                v[14:21].tolist(),
                v[13:14].tolist(),
                v[21:22].tolist(),
            ]
            recorder_arm_left_pose = v[6:13]
            recorder_arm_right_pose = v[14:21]
        else:
            names = [
                r.torso_name,
                r.arm_left_name,
                r.arm_right_name,
                r.effector_names[0],
                r.effector_names[1],
            ]
            types = ["cartesian", "cartesian", "cartesian", "joints", "joints"]
            commands = [
                v[0:7].tolist(),
                v[9:16].tolist(),
                v[17:24].tolist(),
                v[16:17].tolist(),
                v[24:25].tolist(),
            ]
            torso_pose = v[0:7]
            recorder_arm_left_pose = v[9:16]
            recorder_arm_right_pose = v[17:24]

        r.set_different_type_command(
            names, types, commands,
            control_way="direct", use_wbc=True,
        )
        self._emit_cartesian_command(
            torso_pose,
            recorder_arm_left_pose,
            recorder_arm_right_pose,
            control_source=control_source,
        )

    def _emit_cartesian_command(
        self,
        torso_pose: np.ndarray,
        arm_left_pose: np.ndarray,
        arm_right_pose: np.ndarray,
        control_source: Optional[str] = None,
    ) -> None:
        """Mirror the post-transform SDK target into the legacy recorder."""
        callback = self.on_cartesian_command
        if callback is None:
            return
        try:
            head_pose = np.asarray(
                self._head_cartesian_pose_cache,
                dtype=np.float64,
            ).reshape(-1)
            if head_pose.shape != (7,) or not np.all(np.isfinite(head_pose)):
                raise ValueError(f"invalid desired head pose: {head_pose}")
            poses = np.vstack([
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
                np.asarray(torso_pose, dtype=np.float64).reshape(7),
                np.asarray(arm_left_pose, dtype=np.float64).reshape(7),
                np.asarray(arm_right_pose, dtype=np.float64).reshape(7),
                head_pose,
            ])
            try:
                callback(poses, control_source)
            except TypeError:
                callback(poses)
        except Exception:
            logger.warning(
                "Failed to mirror Cartesian command for recorder",
                exc_info=True,
            )

    def _read_eef_state_from_sdk(
        self,
        qpos: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Read legacy 25D or mixed 22D EEF state."""
        if self.debug_sim:
            return None

        self._ensure_sdk_initialized()
        r = self._robot

        if self._eef_torso_mode == EEF_TORSO_QPOS:
            poses = r.get_current_cartesian_pose(
                [r.arm_left_name, r.arm_right_name, r.head_name],
                frame="chassis",
            )
            arm_l_pose = np.asarray(poses[0], dtype=np.float64)
            arm_r_pose = np.asarray(poses[1], dtype=np.float64)
            self._head_cartesian_pose_cache = np.asarray(
                poses[2], dtype=np.float64
            )
            if qpos is None:
                qpos = self._read_qpos_from_sdk()
            qpos_arr = np.asarray(qpos, dtype=np.float64)
            eef_state = np.concatenate([
                qpos_arr[0:4],
                qpos_arr[4:6],
                arm_l_pose,
                qpos_arr[13:14],
                arm_r_pose,
                qpos_arr[21:22],
            ])
        else:
            poses = r.get_current_cartesian_pose(
                [
                    r.torso_name,
                    r.arm_left_name,
                    r.arm_right_name,
                    r.head_name,
                ],
                frame="chassis",
            )
            torso_pose = np.asarray(poses[0], dtype=np.float64)
            arm_l_pose = np.asarray(poses[1], dtype=np.float64)
            arm_r_pose = np.asarray(poses[2], dtype=np.float64)
            self._head_cartesian_pose_cache = np.asarray(
                poses[3], dtype=np.float64
            )

            if qpos is None:
                joint_names = [
                    r.head_name,
                    r.effector_names[0],
                    r.effector_names[1],
                ]
                joint_parts = r.get_current_joints_position(names=joint_names)
                head_qpos = np.asarray(joint_parts[0], dtype=np.float64)
                grip_l = np.asarray(joint_parts[1], dtype=np.float64)
                grip_r = np.asarray(joint_parts[2], dtype=np.float64)
            else:
                qpos_arr = np.asarray(qpos, dtype=np.float64)
                head_qpos = qpos_arr[4:6]
                grip_l = qpos_arr[13:14]
                grip_r = qpos_arr[21:22]

            eef_state = np.concatenate([
                torso_pose,
                head_qpos,
                arm_l_pose,
                grip_l,
                arm_r_pose,
                grip_r,
            ])

        # SDK native tool frame → policy tool frame (fingertip-Z), EEF quats only.
        if self._eef_frame_remap:
            eef_state = EefFrameRemapper.forward(eef_state)
        eef_state = self._invert_eef_grippers(eef_state)
        return eef_state

    # ------------------------------------------------------------------
    # Safety — qpos clamping and chunk validation
    # ------------------------------------------------------------------

    def _log_qpos_clamp(
        self,
        result: QposClampResult,
        *,
        source: str,
    ) -> None:
        if not result.clipped:
            return
        now = time.monotonic()
        interval = (
            self._qpos_safety.warning_interval_s
            if self._qpos_safety is not None
            else 0.0
        )
        for violation in result.violations:
            self._qpos_clamp_counts[violation.index] += 1

        # Aggregate globally by severity. In the worst case this emits one
        # warning and one alarm per interval, rather than one line per joint.
        for severity, is_large in (("small", False), ("large", True)):
            violations = [
                violation
                for violation in result.violations
                if violation.is_large is is_large and violation.is_loggable
            ]
            if not violations:
                continue
            key = (severity, -1)
            last_log_ts = self._qpos_limit_last_log_ts.get(key, float("-inf"))
            if now - last_log_ts < interval:
                continue
            self._qpos_limit_last_log_ts[key] = now
            worst = max(violations, key=lambda item: item.excess)
            log = logger.error if is_large else logger.warning
            frame_text = (
                ""
                if worst.frame is None
                else f" frame={worst.frame}"
            )
            joint_names = sorted({item.name for item in violations})
            log(
                "QPOS LIMIT %s: source=%s violations=%d joints=%s; "
                "worst%s joint=%d(%s) raw=%.6f "
                "clamped=%.6f bounds=[%.6f, %.6f] excess=%.6f "
                "total_clamps=%d",
                "ALARM" if is_large else "CLAMP",
                source,
                len(violations),
                joint_names,
                frame_text,
                worst.index,
                worst.name,
                worst.value,
                worst.clamped_value,
                worst.lower,
                worst.upper,
                worst.excess,
                int(self._qpos_clamp_counts.sum()),
            )

    def _validate_and_clamp_action(self, action: np.ndarray) -> np.ndarray:
        """Check the whole action and clamp joint-valued fields before sending."""
        value = np.asarray(action, dtype=np.float64).ravel()
        if value.shape != (self._action_dimension,):
            raise ValueError(
                f"Action expects ({self._action_dimension},), got {value.shape}"
            )
        if not np.all(np.isfinite(value)):
            raise ValueError("Action contains NaN or Inf")
        out = value.copy()
        if self._qpos_safety is not None and self._action_qpos_indices:
            indices = np.asarray(self._action_qpos_indices, dtype=np.int64)
            result = self._qpos_safety.clamp_subset(
                out[indices], self._action_joint_indices,
            )
            self._log_qpos_clamp(result, source="publish_action")
            out[indices] = result.qpos
        return out

    @staticmethod
    def _parse_gripper_full_close_threshold(config, side) -> Optional[float]:
        key = f"gripper_{side}_full_close_threshold"
        value = config.get(key)
        if value is None:
            return None
        try:
            threshold = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be None or a finite number in [0, 100]") from exc
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(threshold) or not 0.0 <= threshold <= 100.0:
            raise ValueError(f"{key} must be None or a finite number in [0, 100]")
        return threshold

    def _apply_eef_gripper_full_close(self, sdk_value: np.ndarray) -> np.ndarray:
        """Snap enabled EEF grippers to full closure in outgoing SDK commands.

        SDK units are 0=open, 100=closed, independent of invert_gripper.
        Disabled sides and all non-gripper fields are preserved. Never use
        this on observations or reset-target conversion.
        """
        out = np.asarray(sdk_value, dtype=np.float64).copy()
        indices = (
            (13, 21)
            if getattr(self, "_eef_torso_mode", EEF_TORSO_CARTESIAN) == EEF_TORSO_QPOS
            else (16, 24)
        )
        thresholds = getattr(self, "_gripper_full_close_thresholds", (None, None))
        for index, threshold in zip(indices, thresholds):
            if threshold is None:
                continue
            value = np.clip(out[..., index], 0.0, 100.0)
            out[..., index] = np.where(value >= threshold, 100.0, value)
        return out

    def _invert_eef_grippers(
        self,
        value: np.ndarray,
        *,
        control_source: Optional[str] = None,
    ) -> np.ndarray:
        """Map EEF grippers between policy 0..100 and SDK 100..0 conventions."""
        arr = np.asarray(value, dtype=np.float64)
        # Policy commands and holds use the same convention. Conversion
        # happens exactly once at the hardware boundary.
        if not self._invert_gripper:
            return arr.copy()
        gripper_indices = (
            np.asarray([13, 21])
            if getattr(self, "_eef_torso_mode", EEF_TORSO_CARTESIAN)
            == EEF_TORSO_QPOS
            else np.asarray([16, 24])
        )
        out = arr.copy()
        out[..., gripper_indices] = 100.0 - np.clip(
            out[..., gripper_indices],
            0.0,
            100.0,
        )
        return out

    # ------------------------------------------------------------------
    # SDK helpers — robot instance
    # ------------------------------------------------------------------

    def _ensure_sdk_initialized(self):
        if self._robot is not None:
            return
        try:
            from core.astribot_api.astribot_client import Astribot
        except ImportError as e:
            raise ImportError(
                "Failed to import Astribot SDK. Make sure you ran "
                "'source env.sh' and the ROS environment is set up."
            ) from e

        self._robot = Astribot(freq=self._freq)
        self._robot.set_head_follow_effector(True)
        logger.info("Astribot SDK connected (freq=%.0f)", self._freq)
        self._setup_cameras()

    # ------------------------------------------------------------------
    # SDK helpers — camera
    # ------------------------------------------------------------------

    def _setup_cameras(self):
        if self._robot is None:
            return
        self._robot.activate_camera()
        time.sleep(4.0)

        cameras_info = self._robot.get_cameras_info() or {}
        registered_cams: List[str] = []
        for rwi_key in self.cameras:
            sdk_cam = self._camera_map[rwi_key]
            info = cameras_info.get(sdk_cam, {})
            if not info.get("activate", False):
                logger.warning("Camera %s (%s) not activated", rwi_key, sdk_cam)
                continue
            sub = self._robot.register_image_callback(
                sdk_cam, "color", self._on_camera_image, need_decode=True,
            )
            # Keep a hard ref so the subscription is not GC'd.
            self._camera_subscriptions.append(sub)
            registered_cams.append(rwi_key)
            logger.info("Registered camera callback: %s → %s", rwi_key, sdk_cam)

        self._wait_for_camera_frames(registered_cams)

    def _wait_for_camera_frames(
        self, camera_keys: List[str], timeout: float = 5.0, poll_interval: float = 0.1,
    ):
        """Block until all registered cameras have delivered at least one frame."""
        if not camera_keys:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._img_lock:
                missing = [k for k in camera_keys if k not in self._img_buf]
            if not missing:
                logger.info(
                    "All %d cameras ready (first frame received)", len(camera_keys),
                )
                return
            time.sleep(poll_interval)

        with self._img_lock:
            missing = [k for k in camera_keys if k not in self._img_buf]
        if missing:
            logger.warning(
                "Camera startup timeout (%.1fs): still waiting for first frame "
                "from %s — these cameras may be disconnected or malfunctioning",
                timeout, missing,
            )

    def _on_camera_image(self, topic_name, msg, width, height, array: np.ndarray):
        camera_name = self._robot.get_camera_name_from_topic_name(topic_name)
        rwi_key = None
        for k, v in self._camera_map.items():
            if v == camera_name:
                rwi_key = k
                break
        if rwi_key is None:
            return
        if msg.format.lower() != "jpeg":
            return
        ros_ts = _msg_stamp_to_sec(msg)
        if ros_ts is None:
            logger.warning(
                "Camera %s (%s) image message has no readable ROS timestamp; "
                "timestamp alignment checks will skip this camera",
                rwi_key, camera_name,
            )
        rgb = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        with self._img_lock:
            self._img_buf[rwi_key] = rgb
            self._camera_arrival_ts[rwi_key] = time.monotonic()
            if ros_ts is None:
                self._img_ts_buf.pop(rwi_key, None)
            if ros_ts is not None:
                prev_ts = self._last_camera_frame_ts.get(rwi_key)
                if prev_ts is not None:
                    dt = ros_ts - prev_ts
                    if dt < 0 or dt > self._camera_frame_gap_warn_s:
                        logger.warning(
                            "[CAMERA_TS_ANOMALY] Camera callback frame timestamp anomaly: cam=%s "
                            "prev_ts=%.6f current_ts=%.6f dt=%+.6fs threshold=%.3fs",
                            rwi_key, prev_ts, ros_ts, dt, self._camera_frame_gap_warn_s,
                        )
                self._last_camera_frame_ts[rwi_key] = ros_ts
                self._img_ts_buf[rwi_key] = ros_ts

    def _get_cached_camera_images(
        self, *, require_complete: bool = True,
    ) -> Optional[Tuple[Dict[str, np.ndarray], Dict[str, float]]]:
        """Copy latest camera frames.

        By default, return None if any configured camera has no frame yet.
        With require_complete=False, return only the available frames.
        """
        if self.debug_sim:
            images = {}
            for cam in self.cameras:
                img = np.random.randint(
                    0, 255, (self.img_h, self.img_w, 3), dtype=np.uint8,
                )
                cv2.putText(
                    img, f"S1 step={self._step}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                )
                images[cam] = img
            return images, {}

        # Capture frame references and timestamps under the lock. _on_camera_image
        # replaces each buffer entry with a new frame, so readers can copy the saved
        # frames after releasing the lock while callbacks continue receiving images.
        with self._img_lock:
            buf_refs = {cam: self._img_buf.get(cam) for cam in self.cameras}
            image_timestamps = {
                cam: self._img_ts_buf[cam]
                for cam in self.cameras
                if buf_refs[cam] is not None and cam in self._img_ts_buf
            }
            arrival_timestamps = {
                cam: self._camera_arrival_ts[cam]
                for cam in self.cameras
                if buf_refs[cam] is not None and cam in self._camera_arrival_ts
            }

        # TODO: camera freshness - Define when stale images should stop inference
        # or be marked missing in recordings. Until then, warn and return them.
        now = time.monotonic()
        for cam, arrival_ts in arrival_timestamps.items():
            age = now - arrival_ts
            last_warning = self._camera_stale_warn_ts.get(cam, float("-inf"))
            if age > self._camera_frame_gap_warn_s and now - last_warning >= 1.0:
                self._camera_stale_warn_ts[cam] = now
                logger.warning(
                    "[CAMERA_STALE] Camera %s has no new frame for %.3fs "
                    "(warning threshold %.3fs); using cached frame",
                    cam, age, self._camera_frame_gap_warn_s,
                )

        missing = [cam for cam, buf in buf_refs.items() if buf is None]
        if missing and require_complete:
            now = time.monotonic()
            if now - self._camera_missing_warn_last_ts >= 1.0:
                self._camera_missing_warn_last_ts = now
                logger.warning(
                    "Camera frame missing, observation failed: missing=%s",
                    missing,
                )
            return None

        images = {cam: buf.copy() for cam, buf in buf_refs.items() if buf is not None}
        self._check_camera_timestamps(image_timestamps)
        return images, image_timestamps

    def _check_camera_timestamps(self, image_timestamps: Dict[str, float]):
        """Warn on multi-camera skew for the latest observation images."""
        head_ts = image_timestamps.get(self._head_camera_key)
        if head_ts is None:
            return

        for cam, ts in image_timestamps.items():
            if cam == self._head_camera_key:
                continue
            delta = ts - head_ts
            if abs(delta) > self._camera_sync_warn_s:
                logger.warning(
                    "[CAMERA_TS_SKEW] Camera timestamp skew too large: reference=%s ref_ts=%.6f "
                    "cam=%s cam_ts=%.6f delta=%+.6fs threshold=%.3fs",
                    self._head_camera_key, head_ts, cam, ts, delta,
                    self._camera_sync_warn_s,
                )

    # ------------------------------------------------------------------
    # SDK helpers — qpos read
    # ------------------------------------------------------------------

    def _read_qpos_from_sdk(self) -> np.ndarray:
        """Read 22D qpos: torso(4)+head(2)+armL(7)+gripL(1)+armR(7)+gripR(1)."""
        r = self._robot
        names = [
            r.torso_name, r.head_name,
            r.arm_left_name, r.effector_names[0],
            r.arm_right_name, r.effector_names[1],
        ]
        parts = r.get_current_joints_position(names=names)
        return np.concatenate([np.asarray(p, dtype=np.float64) for p in parts])
