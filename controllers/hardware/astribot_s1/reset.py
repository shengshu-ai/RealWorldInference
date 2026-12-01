#!/usr/bin/env python3
"""Reset Astribot S1 to an episode EEF pose after a test run.

Run from the repo root after sourcing the Astribot SDK/ROS environment:

    python controllers/hardware/astribot_s1/reset.py

The script reads a 25D SDK-native EEF target from the hardware YAML config,
prints the current EEF state and target, then sends a blocking SDK Cartesian
reset command.

The 25D EEF order follows ``controllers/hardware/astribot_s1/controller.py``:
torso(7) + head(2) + arm_left(7) + grip_left(1) + arm_right(7) + grip_right(1).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml


EEF_DIM = 25
EEF_SEGMENTS = [
    ("torso", 0, 7),
    ("head", 7, 9),
    ("arm_L", 9, 16),
    ("grip_L", 16, 17),
    ("arm_R", 17, 24),
    ("grip_R", 24, 25),
]


def get_reset_target(config: dict[str, Any]) -> np.ndarray:
    """Read a finite SDK-native 25D reset pose from the hardware config."""
    reset_config = config.get("reset") or {}
    if "eef_pose" not in reset_config:
        raise ValueError("reset.eef_pose is required for Astribot EEF reset")
    try:
        target = np.array(reset_config["eef_pose"], dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("reset.eef_pose must be a finite 25D vector") from exc
    _validate_eef_basic(target, label="reset.eef_pose")
    return target


def _fmt_eef(eef: np.ndarray) -> str:
    lines = []
    for name, start, end in EEF_SEGMENTS:
        vals = " ".join(f"{v:+.4f}" for v in eef[start:end])
        lines.append(f"{name:8s}: [{vals}]")
    return "\n".join(lines)


def _validate_eef_basic(eef: np.ndarray, label: str = "eef") -> None:
    if eef.shape != (EEF_DIM,):
        raise ValueError(f"{label} must have shape ({EEF_DIM},), got {eef.shape}")
    if np.any(np.isnan(eef)) or np.any(np.isinf(eef)):
        raise ValueError(f"{label} contains NaN/Inf")


def _connect_robot(freq: float):
    try:
        from core.astribot_api.astribot_client import Astribot  # type: ignore[import-not-found]
    except ImportError:
        try:
            from astribot_sdk.core.astribot_api.astribot_client import Astribot  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Failed to import Astribot SDK. Run this after sourcing env.sh/ROS "
                "in the Astribot runtime environment."
            ) from exc

    robot = Astribot(freq=freq)
    robot.set_head_follow_effector(True)
    return robot


def _effector_names(robot) -> tuple[str, str]:
    if hasattr(robot, "effector_names"):
        return robot.effector_names[0], robot.effector_names[1]
    return robot.effector_left_name, robot.effector_right_name


def _cartesian_names(robot) -> Sequence[str]:
    effector_left, effector_right = _effector_names(robot)
    return [
        robot.torso_name,
        robot.arm_left_name,
        robot.arm_right_name,
        effector_left,
        effector_right,
    ]


def _split_eef_for_sdk(eef: np.ndarray) -> list[list[float]]:
    return [
        eef[0:7].tolist(),      # torso eef
        eef[9:16].tolist(),     # arm_left eef
        eef[17:24].tolist(),    # arm_right eef
        eef[16:17].tolist(),    # gripper_left
        eef[24:25].tolist(),    # gripper_right
    ]


def _read_current_eef(robot) -> np.ndarray:
    cart_names = [robot.torso_name, robot.arm_left_name, robot.arm_right_name]
    frame = getattr(robot, "chassis_frame_name", "chassis")
    try:
        poses = robot.get_current_cartesian_pose(cart_names, frame=frame)
    except TypeError:
        poses = robot.get_current_cartesian_pose(cart_names)

    effector_left, effector_right = _effector_names(robot)
    joint_names = [robot.head_name, effector_left, effector_right]
    joint_parts = robot.get_current_joints_position(names=joint_names)

    return np.concatenate(
        [
            np.asarray(poses[0], dtype=np.float64),
            np.asarray(joint_parts[0], dtype=np.float64),
            np.asarray(poses[1], dtype=np.float64),
            np.asarray(joint_parts[1], dtype=np.float64),
            np.asarray(poses[2], dtype=np.float64),
            np.asarray(joint_parts[2], dtype=np.float64),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset Astribot S1 to an EEF pose.")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml"),
        help="Hardware YAML containing reset.eef_pose (SDK-native frame).",
    )
    parser.add_argument("--duration", type=float, default=3.0, help="Move duration in seconds.")
    parser.add_argument("--freq", type=float, default=250.0, help="Astribot SDK frequency.")
    parser.add_argument("--dry-run", action="store_true", help="Print the target without connecting.")
    args = parser.parse_args()

    if args.duration <= 0:
        raise ValueError("--duration must be positive")
    if args.freq <= 0:
        raise ValueError("--freq must be positive")

    with args.config.open(encoding="utf-8") as config_file:
        target = get_reset_target(yaml.safe_load(config_file))

    print(f"Using reset.eef_pose from {args.config}:")
    print("\nReset target EEF:")
    print(_fmt_eef(target))
    print("\nNote: head is retained in the 25D layout but is not sent by SDK Cartesian reset.")

    if args.dry_run:
        return 0

    robot = _connect_robot(freq=args.freq)
    current = _read_current_eef(robot)
    _validate_eef_basic(current, label="current EEF")

    print("\nCurrent EEF:")
    print(_fmt_eef(current))
    print(
        "\nMoving to reset EEF target with SDK move_cartesian_pose "
        f"over {args.duration:.2f}s..."
    )

    robot.move_cartesian_pose(
        list(_cartesian_names(robot)),
        _split_eef_for_sdk(target),
        duration=args.duration,
        use_wbc=True,
    )

    print("Reset command finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
