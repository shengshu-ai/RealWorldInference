"""RWI controller for two Piper arms exposed through ROS2."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import numpy as np

from controllers.hardware.controller import HardwareRobot
from utils.message import Action, Observation

from .data_wrapper import ActionWrapper, ObservationWrapper


class PiperRobot(HardwareRobot):
    def __init__(self, config: Dict[str, Any], in_collect: bool = False):
        super().__init__(config=config, in_collect=in_collect)
        from controllers.hardware.action_layout import validate_action_layout

        self.action_contract_dim = validate_action_layout({**config, "type": "piper"})
        if self.action_type not in ("qpos", "eef"):
            raise ValueError(f"Unsupported Piper action_type: {self.action_type!r}")
        self._action_dimension = 14 if self.action_type == "qpos" else 16
        configured_dim = (config.get("layout") or {}).get("dim")
        if configured_dim is not None and configured_dim != self._action_dimension:
            raise ValueError(
                f"Piper {self.action_type} layout dim must be {self._action_dimension}, "
                f"got {configured_dim!r}"
            )
        try:
            import rclpy
            from .ros_operator import Ros2Runtime, RosOperator
        except ImportError as exc:
            raise ImportError("PiperController requires ROS2 rclpy") from exc
        self._rclpy = rclpy
        self._owns_rclpy_context = not rclpy.ok()
        if self._owns_rclpy_context:
            rclpy.init()
        self.ros_operator = RosOperator(config, in_collect=in_collect)
        self.runtime = Ros2Runtime(self.ros_operator)
        self.running = False
        self.feedback_timeout = float(config.get("feedback_timeout", 0.5))
        self.feedback_recovery_grace = max(
            0.0, float(config.get("feedback_recovery_grace", 0.25))
        )
        self.auto_enable = bool(config.get("auto_enable", True)) and not in_collect
        self.enable_timeout = float(config.get("enable_timeout", 5.0))
        self.disable_on_stop = bool(config.get("disable_on_stop", False))
        self._closed = False

    def start(self) -> None:
        if self.running:
            return
        if self._closed:
            raise RuntimeError("PiperController cannot be restarted after stop()")
        self.runtime.start()
        self.running = True
        try:
            feedback_timeout = max(5.0, self.feedback_timeout * 10.0)
            deadline = time.monotonic() + feedback_timeout
            while time.monotonic() < deadline:
                if self.ros_operator.has_fresh_feedback(self.feedback_timeout):
                    break
                time.sleep(0.05)
            else:
                diagnostics = self.ros_operator.get_feedback_diagnostics()
                raise RuntimeError(
                    "Timed out waiting for valid Piper ROS2 feedback; "
                    f"diagnostics={diagnostics}. "
                    "arm_status=4 means target position exceeds a Piper limit."
                )

            if self.auto_enable:
                results = self.ros_operator.set_enabled_both(True, self.enable_timeout)
                self.ros_operator.get_logger().info(f"Piper enable results: {results}")
                failed = [side for side, ok in results.items() if not ok]
                if failed:
                    raise RuntimeError(f"Failed to enable Piper arm(s): {', '.join(failed)}")
        except Exception:
            self.running = False
            self._close_ros()
            raise

    def stop(self) -> None:
        if self._closed:
            return
        if self.running and self.disable_on_stop and not self.in_collect:
            for side in ("left", "right"):
                if not self.ros_operator.set_enabled(side, False, self.enable_timeout):
                    self.ros_operator.get_logger().warning(f"Failed to disable Piper {side} arm")
        self.running = False
        self._close_ros()

    def _close_ros(self) -> None:
        if self._closed:
            return
        self.runtime.stop()
        self.ros_operator.destroy_node()
        if self._owns_rclpy_context and self._rclpy.ok():
            self._rclpy.shutdown()
        self._closed = True

    def get_observation(
        self, *, require_cameras: bool = True,
    ) -> Optional[Observation]:
        raw = self.ros_operator.get_observation(require_cameras=require_cameras)
        if raw is None:
            return None
        return ObservationWrapper.wrap(raw, self.action_type, allow_partial=require_cameras is False)

    def publish_action(self, action: Action) -> None:
        if not self.running:
            raise RuntimeError("PiperController is not started")
        low_level = ActionWrapper.wrap(action, self.action_type)
        if not self._wait_for_feedback(self.ros_operator.has_fresh_feedback):
            diagnostics = self.ros_operator.get_feedback_diagnostics()
            status_fault = any(
                info.get("arm_status") not in (None, 0)
                or info.get("err_code") not in (None, 0)
                for info in diagnostics.values()
            )
            if status_fault:
                raise RuntimeError(
                    "Piper arm status is not ready; refusing to publish action: "
                    f"diagnostics={diagnostics}"
                )
            raise RuntimeError(
                "Piper joint/status feedback is stale; refusing to publish action: "
                f"diagnostics={diagnostics}"
            )
        if self.action_type == "eef" and not self._wait_for_feedback(
            self.ros_operator.has_fresh_eef_feedback
        ):
            raise RuntimeError("Piper EEF feedback is stale; refusing to publish action")
        if self.config.get("binary_gripper", False):
            # Apply after interpolation; low-level gripper widths are in metres.
            for side in ("left", "right"):
                low_level[side][-1] = 0.0 if low_level[side][-1] < 0.035 else 0.07
        else:
            for side in ("left", "right"):
                offset_m = self.config.get(f"{side}_gripper_close_offset_m", 0.0)
                if offset_m > 0.0:
                    low_level[side][-1] = max(0.0, low_level[side][-1] - offset_m)
        if self.action_type == "eef":
            self.ros_operator.publish_eef_action(low_level["left"], low_level["right"])
        else:
            self.ros_operator.publish_qpos_action(low_level["left"], low_level["right"])

    def _wait_for_feedback(self, is_fresh: Callable[[float], bool]) -> bool:
        """Wait through the configured recovery grace for one feedback stream."""
        deadline = time.monotonic() + self.feedback_recovery_grace
        while not is_fresh(self.feedback_timeout):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        return is_fresh(self.feedback_timeout)

    def reset(self):
        raise NotImplementedError("Piper reset is intentionally not automatic; use a guarded action script")
