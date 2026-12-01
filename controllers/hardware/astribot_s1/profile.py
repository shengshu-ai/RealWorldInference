"""Astribot S1 action layouts."""

from configs.profiles import ActionLayoutInfo, RobotProfile
from utils.action_components import EEF, Qpos, derive_layout


# Field order is the controller-facing action contract. Head occupies its
# slots in every layout, but the SDK controls it through effector following.
SUPPORTED_ACTION_LAYOUTS = (
    ("qpos", None, (("torso", "qpos", 4), ("head", "ignored", 2),
        ("left_arm", "qpos", 7), ("left_gripper", "gripper", 1),
        ("right_arm", "qpos", 7), ("right_gripper", "gripper", 1))),
    ("eef", "cartesian", (("torso", "eef", 7), ("head", "ignored", 2),
        ("left_arm", "eef", 7), ("left_gripper", "gripper", 1),
        ("right_arm", "eef", 7), ("right_gripper", "gripper", 1))),
    ("eef", "qpos", (("torso", "qpos", 4), ("head", "ignored", 2),
        ("left_arm", "eef", 7), ("left_gripper", "gripper", 1),
        ("right_arm", "eef", 7), ("right_gripper", "gripper", 1))),
)


def _components_for(action_type: str, torso_mode: str | None) -> tuple:
    """Derive executor layout components from the supported robot contract."""
    parts = next(
        parts for kind, torso, parts in SUPPORTED_ACTION_LAYOUTS
        if kind == action_type and torso == torso_mode
    )
    return tuple(
        EEF(rot="xyzw") if mode == "eef" else Qpos(dim=dim)
        for _, mode, dim in parts
    )


class AstribotS1Profile(RobotProfile):
    """Astribot S1 layouts: 25D EEF, mixed 22D EEF, and 22D qpos.

    Head positions remain in the observation and action layouts, but action
    targets are ignored while the SDK handles head following.
    """

    name = "astribot_s1"
    control_freq = 50

    urdf_path = "../astribot_config/robot_config/astribot_s1/model/astribot_whole_body_with_head.urdf"

    eef_layout = _components_for("eef", "cartesian")
    mixed_eef_layout = _components_for("eef", "qpos")
    qpos_layout = _components_for("qpos", None)

    eef_jump_threshold = 0.05   # m
    qpos_jump_threshold = 0.2   # rad

    @classmethod
    def get_mixed_eef_layout_info(cls) -> ActionLayoutInfo:
        dim, quat_segments, gripper_indices, xyz_segments = derive_layout(
            cls.mixed_eef_layout
        )
        no_filter_indices = (
            [i for start, length in quat_segments for i in range(start, start + length)]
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
