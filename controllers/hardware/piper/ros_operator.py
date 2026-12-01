"""ROS2 transport for two Piper arms.

This module handles ROS messages. Piper joint angles use radians and gripper
widths use metres throughout RWI and on the ROS JointState wire.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from agx_arm_msgs.msg import AgxArmStatus
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_srvs.srv import SetBool

from .data_wrapper import (
    convert_eef_pose_frame,
    normalize_eef_action,
    validate_eef_calibration,
)

try:
    from cv_bridge import CvBridge
except ImportError:  # pragma: no cover - only needed when camera topics are configured
    CvBridge = None


JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")


def _resolve_camera_topics(config: Dict[str, Any]) -> Dict[str, str]:
    """Resolve ``camera_names`` using the conventional ``img_<name>_topic`` keys."""
    camera_config = config.get("camera_config", {}) or {}
    topics = {}
    for name in list(config.get("camera_names", []) or []):
        key = f"img_{name}_topic"
        topic = camera_config.get(key)
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError(
                f"Piper camera_config.{key} must be a non-empty ROS topic"
            )
        topics[name] = topic
    return topics


def _resolve_arm_endpoints(
    arm_config: Dict[str, Any], key_pattern: str,
) -> Dict[str, str]:
    """Require both arm endpoint names from the hardware configuration."""
    endpoints = {}
    for side in ("left", "right"):
        key = key_pattern.format(side=side)
        value = arm_config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Piper arm_config.{key} must be a non-empty ROS endpoint"
            )
        endpoints[side] = value
    return endpoints


class RosOperator(Node):
    def __init__(self, config: Dict[str, Any], in_collect: bool = False):
        self._eef_frame_remap = bool(config.get("eef_frame_remap", True))
        self._right_base_to_left_base = None
        self._tcp_offset_m = None
        if self._eef_frame_remap:
            for key in ("right_base_to_left_base", "eef_tcp_offset_m"):
                if key not in config:
                    raise ValueError(f"Piper eef_frame_remap requires {key}")
            self._right_base_to_left_base, self._tcp_offset_m = (
                validate_eef_calibration(
                    config["right_base_to_left_base"], config["eef_tcp_offset_m"],
                )
            )
        arm = config.get("arm_config", {}) or {}
        if not isinstance(arm, dict):
            raise ValueError("Piper arm_config must be a mapping of ROS endpoints")
        self.feedback_topics = _resolve_arm_endpoints(
            arm, "feedback_{side}_topic",
        )
        self.command_topics = _resolve_arm_endpoints(
            arm, "controller_{side}_topic",
        )
        self.eef_feedback_topics = _resolve_arm_endpoints(
            arm, "end_pose_{side}_topic",
        )
        self.eef_command_topics = _resolve_arm_endpoints(
            arm, "eef_controller_{side}_topic",
        )
        self.enable_services = _resolve_arm_endpoints(
            arm, "enable_{side}_service",
        )
        self.status_topics = _resolve_arm_endpoints(arm, "status_{side}_topic")
        self._camera_topics = _resolve_camera_topics(config)
        super().__init__("agx_arm_hardware_operator")
        self.config = config
        self.in_collect = in_collect
        self._lock = threading.RLock()
        self._latest: Dict[str, Optional[np.ndarray]] = {"left": None, "right": None}
        self._latest_ts: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._latest_eef: Dict[str, Optional[np.ndarray]] = {"left": None, "right": None}
        self._latest_eef_ts: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._status_ok: Dict[str, Optional[bool]] = {"left": None, "right": None}
        self._status_code: Dict[str, Optional[int]] = {"left": None, "right": None}
        self._err_code: Dict[str, Optional[int]] = {"left": None, "right": None}
        self._status_ts: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._images: Dict[str, np.ndarray] = {}
        self._bridge = CvBridge() if CvBridge is not None else None
        self._image_logged = set()
        self._action_logged = set()
        # Absolute EEF actions are often repeated while AsyncExecutor is
        # waiting for the next policy chunk.  Re-sending an unchanged pose at
        # 50 Hz makes every repeat invoke a synchronous MOVE_P plus a gripper
        # CAN command in agx_arm_ros, which can starve feedback.  Keep the
        # last native command so exact holds become a no-op.
        self._last_eef_native: Dict[str, Optional[np.ndarray]] = {
            "left": None,
            "right": None,
        }

        self._subs = [
            self.create_subscription(JointState, self.feedback_topics[side],
                                     lambda msg, s=side: self._joint_callback(s, msg), 10)
            for side in ("left", "right")
        ]
        self._status_subs = [
            self.create_subscription(AgxArmStatus, self.status_topics[side],
                                     lambda msg, s=side: self._status_callback(s, msg), 10)
            for side in ("left", "right")
        ]
        self._eef_subs = [
            self.create_subscription(PoseStamped, self.eef_feedback_topics[side],
                                     lambda msg, s=side: self._eef_callback(s, msg), 10)
            for side in ("left", "right")
        ]
        self._qpos_pubs = {} if in_collect else {
            side: self.create_publisher(JointState, self.command_topics[side], 10)
            for side in ("left", "right")
        }
        self._eef_pubs = {} if in_collect else {
            side: self.create_publisher(PoseStamped, self.eef_command_topics[side], 10)
            for side in ("left", "right")
        }
        self._enable_clients = {} if in_collect else {
            side: self.create_client(SetBool, self.enable_services[side])
            for side in ("left", "right")
        }

        self._image_subs = []
        if self._camera_topics and self._bridge is None:
            raise ImportError("camera_names is configured but cv_bridge is unavailable")
        for name, topic in self._camera_topics.items():
            self._image_subs.append(
                self.create_subscription(Image, topic,
                                         lambda msg, n=name: self._image_callback(n, msg), 5)
            )
        self.get_logger().info(
            f"Piper ROS bridge ready: action_type={config.get('action_type', 'qpos')} "
            f"qpos_topics={self.command_topics} eef_topics={self.eef_command_topics} "
            f"cameras={self._camera_topics}"
        )

    def _joint_callback(self, side: str, msg: JointState) -> None:
        values = {name: float(value) for name, value in zip(msg.name, msg.position)}
        if any(name not in values for name in JOINT_NAMES[:6]):
            return
        vector = np.asarray([values.get(name, 0.0) for name in JOINT_NAMES], dtype=np.float32)
        if not np.all(np.isfinite(vector)):
            return
        with self._lock:
            self._latest[side] = vector
            self._latest_ts[side] = time.time()

    def _image_callback(self, name: str, msg: Image) -> None:
        try:
            image = self._bridge.imgmsg_to_cv2(msg, "rgb8").copy()
        except Exception as exc:
            self.get_logger().warning(f"Failed to decode {name} image: {exc}")
            return
        with self._lock:
            self._images[name] = image
        if name not in self._image_logged:
            self._image_logged.add(name)
            self.get_logger().info(f"First image received: {name} shape={image.shape}")

    def _eef_callback(self, side: str, msg: PoseStamped) -> None:
        pose = msg.pose
        vector = np.asarray([
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ], dtype=np.float32)
        quat_norm = float(np.linalg.norm(vector[3:7]))
        if not np.all(np.isfinite(vector)) or quat_norm < 1e-8:
            return
        vector[3:7] /= quat_norm
        if self._eef_frame_remap:
            try:
                vector = convert_eef_pose_frame(
                    vector,
                    side=side,
                    right_base_to_left_base=self._right_base_to_left_base,
                    tcp_offset_m=self._tcp_offset_m,
                )
            except ValueError as exc:
                self.get_logger().warning(f"Failed to convert {side} EEF frame: {exc}")
                return
        with self._lock:
            self._latest_eef[side] = vector
            self._latest_eef_ts[side] = time.time()

    def _status_callback(self, side: str, msg: AgxArmStatus) -> None:
        with self._lock:
            self._status_code[side] = int(msg.arm_status)
            err = int(getattr(msg, "err_status", 0))
            limits = any(bool(v) for v in getattr(msg, "joint_angle_limit", []))
            # In pyAgxArm these flags are error bits: False means the joint
            # communication is healthy, True means a communication fault.
            comm = getattr(msg, "communication_status_joint", [])
            comm_bad = any(bool(v) for v in comm)
            self._err_code[side] = err
            self._status_ok[side] = self._status_code[side] == 0 and err == 0 and not limits and not comm_bad
            self._status_ts[side] = time.time()

    def get_feedback_diagnostics(self) -> Dict[str, Dict[str, Any]]:
        """Return the latest feedback/status values for startup diagnostics."""
        now = time.time()
        with self._lock:
            return {
                side: {
                    "age_s": None if self._status_ts[side] <= 0 else now - self._status_ts[side],
                    "arm_status": self._status_code[side],
                    "err_code": self._err_code[side],
                    "joint_age_s": None if self._latest_ts[side] <= 0 else now - self._latest_ts[side],
                }
                for side in ("left", "right")
            }

    def get_observation(
        self, *, require_cameras: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Read cached feedback and images; recording may request partial data."""
        allow_partial = require_cameras is False
        with self._lock:
            left, right = self._latest["left"], self._latest["right"]
            qpos = None
            if left is not None and right is not None:
                qpos = np.concatenate([left, right]).astype(np.float32)
            eef = None
            if (qpos is not None and self._latest_eef["left"] is not None
                    and self._latest_eef["right"] is not None):
                left_eef = np.concatenate([self._latest_eef["left"], left[6:7]])
                right_eef = np.concatenate([self._latest_eef["right"], right[6:7]])
                eef = np.concatenate([left_eef, right_eef]).astype(np.float32)
            if self.config.get("action_type", "qpos") == "eef" and eef is None:
                raise ValueError("Piper EEF observation is unavailable")
            if not allow_partial and qpos is None:
                return None
            images = {name: image.copy() for name, image in self._images.items()}
            timestamp = max(self._latest_ts.values()) if qpos is not None else None
            if eef is not None:
                timestamp = max(timestamp, *self._latest_eef_ts.values())
        if require_cameras and any(name not in images for name in self._camera_topics):
            return None
        return {"qpos": qpos, "eef": eef,
                "images": images, "timestamp": timestamp}

    def publish_qpos_action(self, left: np.ndarray, right: np.ndarray) -> None:
        if self.in_collect:
            raise RuntimeError("Piper action publishing is disabled in collection mode")
        for side, vector in (("left", left), ("right", right)):
            values = np.asarray(vector, dtype=np.float64).reshape(-1)
            if values.size != 7 or not np.all(np.isfinite(values)):
                raise ValueError(f"Piper {side} action must be seven finite values")
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(JOINT_NAMES)
            msg.position = values.tolist()
            self._qpos_pubs[side].publish(msg)
            if side not in self._action_logged:
                self._action_logged.add(side)
                self.get_logger().info(f"First qpos action published on {self.command_topics[side]}")

    def publish_eef_action(self, left: np.ndarray, right: np.ndarray) -> None:
        """Publish absolute poses in each arm's base frame.

        Each input is canonical55-style ``xyz + quaternion_xyzw + gripper`` in
        metres/radians, with both arms expressed in ``left_base`` and the
        configured source-EEF-z TCP offset baked into xyz. It is converted back
        to each Piper arm's native base/tool frame before publishing.
        """
        if self.in_collect:
            raise RuntimeError("Piper action publishing is disabled in collection mode")
        for side, vector in (("left", left), ("right", right)):
            try:
                if self._eef_frame_remap:
                    vector = convert_eef_pose_frame(
                        vector,
                        side=side,
                        inverse=True,
                        right_base_to_left_base=self._right_base_to_left_base,
                        tcp_offset_m=self._tcp_offset_m,
                    )
                # The ROS wire uses xyzw directly; no Euler conversion is needed.
                vector = normalize_eef_action(vector)
                quat_values = vector[3:7]
            except ValueError as exc:
                raise ValueError(f"Piper {side} EEF action is invalid: {exc}") from exc
            # Compare the physical ROS command, not Euler angles.  The same
            # quaternion can have two signs and scipy may choose different
            # Euler branches for it; neither should defeat duplicate
            # suppression.
            comparison_quat = quat_values.copy()
            first_nonzero = np.flatnonzero(np.abs(comparison_quat) > 1e-12)
            if first_nonzero.size and comparison_quat[first_nonzero[0]] < 0.0:
                comparison_quat *= -1.0
            native = np.concatenate([
                vector[:3],
                comparison_quat,
                vector[7:8],
            ])
            previous = self._last_eef_native[side]
            if previous is not None and np.array_equal(native, previous):
                continue
            msg = PoseStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = vector[:3].tolist()
            msg.pose.orientation.x = float(quat_values[0])
            msg.pose.orientation.y = float(quat_values[1])
            msg.pose.orientation.z = float(quat_values[2])
            msg.pose.orientation.w = float(quat_values[3])
            self._eef_pubs[side].publish(msg)
            grip = JointState()
            grip.header = msg.header
            grip.name = ["gripper"]
            grip.position = [float(vector[7])]
            self._qpos_pubs[side].publish(grip)
            self._last_eef_native[side] = native.copy()
            if f"eef:{side}" not in self._action_logged:
                self._action_logged.add(f"eef:{side}")
                self.get_logger().info(f"First EEF action published on {self.eef_command_topics[side]}")

    def set_enabled(self, side: str, enabled: bool, timeout: float) -> bool:
        """Request one arm's enable state and wait for the service response."""
        if self.in_collect:
            raise RuntimeError("Piper enable services are unavailable in collection mode")
        if side not in self._enable_clients:
            raise ValueError(f"Unknown Piper arm side: {side!r}")
        timeout = max(0.1, float(timeout))
        client = self._enable_clients[side]
        if not client.wait_for_service(timeout_sec=timeout):
            self.get_logger().error(f"Enable service {self.enable_services[side]} is unavailable")
            return False

        request = SetBool.Request()
        request.data = bool(enabled)
        future = client.call_async(request)
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            self.get_logger().error(f"Timed out calling {self.enable_services[side]}")
            return False
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().error(f"Enable service {self.enable_services[side]} failed: {exc}")
            return False
        return bool(response is not None and response.success)

    def set_enabled_both(self, enabled: bool, timeout: float) -> Dict[str, bool]:
        """Send both arm enable requests before waiting for either response."""
        if self.in_collect:
            raise RuntimeError("Piper enable services are unavailable in collection mode")
        timeout = max(0.1, float(timeout))
        deadline = time.monotonic() + timeout
        futures = {}
        results = {"left": False, "right": False}

        for side in ("left", "right"):
            remaining = max(0.0, deadline - time.monotonic())
            client = self._enable_clients[side]
            if not client.wait_for_service(timeout_sec=remaining):
                self.get_logger().error(f"Enable service {self.enable_services[side]} is unavailable")
                continue
            request = SetBool.Request()
            request.data = bool(enabled)
            futures[side] = client.call_async(request)

        while futures and time.monotonic() < deadline:
            if all(future.done() for future in futures.values()):
                break
            time.sleep(0.01)

        for side, future in futures.items():
            if not future.done():
                self.get_logger().error(f"Timed out calling {self.enable_services[side]}")
                continue
            try:
                response = future.result()
                results[side] = bool(response is not None and response.success)
            except Exception as exc:
                self.get_logger().error(f"Enable service {self.enable_services[side]} failed: {exc}")
        return results

    def has_fresh_feedback(self, timeout: float) -> bool:
        """Return whether both arms have feedback newer than ``timeout`` seconds."""
        now = time.time()
        with self._lock:
            feedback_ok = all(
                value is not None and now - self._latest_ts[side] <= timeout
                for side, value in self._latest.items()
            )
            status_ok = all(
                self._status_ok[side] is True and now - self._status_ts[side] <= timeout
                for side in ("left", "right")
            )
            return feedback_ok and status_ok

    def has_fresh_eef_feedback(self, timeout: float) -> bool:
        """Return whether both absolute EEF pose streams are fresh."""
        now = time.time()
        with self._lock:
            return all(
                value is not None and now - self._latest_eef_ts[side] <= timeout
                for side, value in self._latest_eef.items()
            )



class Ros2Runtime:
    """Own the ROS2 executor used by a controller running inside RWI."""

    def __init__(self, operator: RosOperator):
        self.operator = operator
        self.executor = MultiThreadedExecutor(num_threads=2)
        self.executor.add_node(operator)
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._spin, name="piper-ros2-spin", daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        while self._running and rclpy.ok():
            self.executor.spin_once(timeout_sec=0.1)

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.executor.remove_node(self.operator)
        self.executor.shutdown()
