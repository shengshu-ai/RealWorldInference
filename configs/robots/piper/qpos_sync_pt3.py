"""Dual Piper PT-3 qpos validation with drain-before-infer execution."""

from controllers.hardware.piper.profile import PiperProfile
from configs.schema import (
    ActionConfig,
    ActionPartConfig,
    ActionLayoutConfig,
    BlendConfig,
    Config,
    ControllerConfig,
    FilterConfig,
    InterpolationConfig,
    JumpDetectionConfig,
    ObservationConfig,
    RTCConfig,
    direct_settings,
)
from utils.identity import get_client_id


layout_info = PiperProfile.get_qpos_layout_info()
CONTROL_FREQ = PiperProfile.control_freq
PLAN_FREQ = 7
server, inference = direct_settings()

config = Config(
    client_id=get_client_id(),
    server=server,
    inference=inference,
    controller=ControllerConfig(
        require_action_parts=True,
        action_parts=[
            ActionPartConfig(name="left_arm", mode="qpos", dim=6),
            ActionPartConfig(name="left_gripper", mode="gripper", dim=1),
            ActionPartConfig(name="right_arm", mode="qpos", dim=6),
            ActionPartConfig(name="right_gripper", mode="gripper", dim=1),
        ],
        type="piper",
        action_type="qpos",
        control_freq=CONTROL_FREQ,
        binary_gripper=False,
        left_gripper_close_offset_m=0,
        right_gripper_close_offset_m=0,
        layout=ActionLayoutConfig(
            dim=layout_info.dim,
            quat_segments=layout_info.quat_segments,
            gripper_indices=layout_info.gripper_indices,
            no_filter_indices=layout_info.no_filter_indices,
            xyz_segments=layout_info.xyz_segments,
            jump_threshold=layout_info.jump_threshold,
        ),
    ),
    observation=ObservationConfig(publish_rate=PLAN_FREQ),
    action=ActionConfig(
        async_mode="sync",
        action_rate=PLAN_FREQ,
        chunk_rate=PLAN_FREQ,
        publish_rate=CONTROL_FREQ,
        async_min_remaining=1,
        blend=BlendConfig(enabled=True),
        interpolation=InterpolationConfig(
            enabled=True,
            class_="TimeBasedInterpolation",
            publish_rate=CONTROL_FREQ,
            action_rate=PLAN_FREQ,
            quat_segments=None,
        ),
        jump_detection=JumpDetectionConfig(
            mode="interpolate",
            threshold=layout_info.jump_threshold,
        ),
        rtc=RTCConfig(inference_delay=4),
        max_chunk_frames=24,
    ),
    filter=FilterConfig(
        apply_to="rollout",
        enabled=False,
        type="ema",
        alpha=0.9,
        ignore_indices=layout_info.no_filter_indices,
    ),
    debug_sim=False,
)
