"""Robot hardware profiles.

A RobotProfile describes the physical characteristics of a robot,
including its action space layouts. This is the single source of truth
for hardware-specific constants that downstream code (executors,
interpolators, filters) needs.

Robot-specific profiles live in their hardware packages.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from utils.action_components import derive_layout


@dataclass
class ActionLayoutInfo:
    """Derived action space layout information."""
    dim: int
    quat_segments: List[Tuple[int, int]]
    gripper_indices: List[int]
    no_filter_indices: List[int]
    xyz_segments: List[Tuple[int, int]]
    jump_threshold: float


class RobotProfile:
    """Base profile. Subclasses fill in name / control_freq / layouts."""

    name: str = "unknown"
    control_freq: int = 50

    eef_layout: Optional[Tuple] = None
    qpos_layout: Optional[Tuple] = None

    # Set this when ``qpos_layout`` does not encode gripper slots through
    # 1-D Qpos components (i.e. derive_layout can't pick them up).
    qpos_gripper_indices: Optional[List[int]] = None

    # Layout defaults for AsyncExecutor dense-command jump checks.
    # EEF: max allowed position change (m) on any single EEF xyz triplet.
    # Qpos: max allowed |Δ| (rad) on any single joint.
    # Subclasses MUST set these — no default, since the right value depends
    # on the robot's reachable workspace and joint speed limits.
    eef_jump_threshold: Optional[float] = None
    qpos_jump_threshold: Optional[float] = None

    @classmethod
    def get_eef_layout_info(cls) -> ActionLayoutInfo:
        if cls.eef_layout is None:
            raise NotImplementedError(f"{cls.__name__} does not define eef_layout")
        if cls.eef_jump_threshold is None:
            raise NotImplementedError(f"{cls.__name__} must set eef_jump_threshold")
        dim, quat_segments, gripper_indices, xyz_segments = derive_layout(cls.eef_layout)
        no_filter_indices = (
            [i for s, l in quat_segments for i in range(s, s + l)]
            + gripper_indices
        )
        return ActionLayoutInfo(
            dim=dim,
            quat_segments=quat_segments,
            gripper_indices=gripper_indices,
            no_filter_indices=no_filter_indices,
            xyz_segments=xyz_segments,
            jump_threshold=cls.eef_jump_threshold,
        )

    @classmethod
    def get_qpos_layout_info(cls) -> ActionLayoutInfo:
        if cls.qpos_layout is None:
            raise NotImplementedError(f"{cls.__name__} does not define qpos_layout")
        if cls.qpos_jump_threshold is None:
            raise NotImplementedError(f"{cls.__name__} must set qpos_jump_threshold")
        dim, _, auto_gripper_indices, _ = derive_layout(cls.qpos_layout)
        gripper_indices = (
            cls.qpos_gripper_indices
            if cls.qpos_gripper_indices is not None
            else auto_gripper_indices
        )
        return ActionLayoutInfo(
            dim=dim,
            quat_segments=[],
            gripper_indices=gripper_indices,
            no_filter_indices=gripper_indices,
            xyz_segments=[],
            jump_threshold=cls.qpos_jump_threshold,
        )
