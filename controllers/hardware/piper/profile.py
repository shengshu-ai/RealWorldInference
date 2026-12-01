"""Dual Piper action layouts."""

from configs.profiles import RobotProfile
from utils.action_components import EEF, Qpos


# The controller currently supports both arms in the same control mode.
SUPPORTED_ACTION_LAYOUTS = (
    ("qpos", None, (("left_arm", "qpos", 6), ("left_gripper", "gripper", 1),
                    ("right_arm", "qpos", 6), ("right_gripper", "gripper", 1))),
    ("eef", None, (("left_arm", "eef", 7), ("left_gripper", "gripper", 1),
                   ("right_arm", "eef", 7), ("right_gripper", "gripper", 1))),
)


def _components_for(action_type: str) -> tuple:
    """Derive interpolation and filter fields from the supported layout."""
    parts = next(
        parts for kind, _, parts in SUPPORTED_ACTION_LAYOUTS
        if kind == action_type
    )
    return tuple(
        EEF(rot="xyzw") if mode == "eef" else Qpos(dim=dim)
        for _, mode, dim in parts
    )


class PiperProfile(RobotProfile):
    """Dual Piper arms: 12 joints plus two grippers."""

    name = "piper"
    control_freq = 50
    eef_layout = _components_for("eef")
    qpos_layout = _components_for("qpos")
    eef_jump_threshold = 0.05
    qpos_jump_threshold = 0.2
