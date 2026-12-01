"""Astribot S1 - EEF AsyncExecutor async mode configuration.

This is the primary Python config for Astribot S1 async RTC EEF mode.

AsyncExecutor-specific notes:
- ``action.chunk_rate`` is the policy waypoint rate. It is used to timestamp
  waypoints in the action buffer.
- ``action.publish_rate`` is the controller publish loop rate.
- ``action.interpolation`` densifies waypoints from ``chunk_rate`` to
  ``publish_rate`` before sending them to the controller.
- ``action.blend`` is separate from interpolation: it blends overlapping
  timestamp-aligned waypoint chunks when a new policy action arrives.
"""

from math import radians

from configs.schema import (
    ActionPartConfig,
    ActionConfig,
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
from controllers.hardware.astribot_s1.profile import AstribotS1Profile
from utils.identity import get_client_id


layout_info = AstribotS1Profile.get_eef_layout_info()

server, inference = direct_settings()

# --- Robot controller ---
CONTROLLER_TYPE = "astribot_s1"
ACTION_TYPE = "eef"
CONTROL_FREQ = 50  # Hardware control loop rate; independent of action.publish_rate.
INVERT_GRIPPER = True
EEF_FRAME_REMAP = True  # Set False if the policy uses the SDK-native EEF tool frame.
USE_CAM_TORSO = False

# --- Observation publishing ---
OBSERVATION_PUBLISH_RATE = 5

# --- Action execution ---
PLAN_FREQ = 5
ACTION_PUBLISH_RATE = 50  # Dense controller publish stream rate; independent of CONTROL_FREQ.
ASYNC_MODE = "rtc"  # rtc, async, sync
ASYNC_MIN_REMAINING = 20
BLEND_ENABLED = False
BLEND_CURVE = "smoothstep_mid"
BLEND_EXP_K = 5
INTERPOLATION_ENABLED = True
INTERPOLATION_CLASS = "EefCubicRotationInterpolation"
JUMP_DETECTION_MODE = "interpolate"
EEF_JUMP_THRESHOLD_M = 0.020  # Pre-interpolation EEF waypoint XYZ jump threshold, in meters.
EEF_ROTATION_JUMP_THRESHOLD_RAD = radians(30.0)  # Initial per-waypoint angular limit.
INFERENCE_DELAY = 5

# --- Low-pass filter ---
FILTER_ENABLED = False
FILTER_TYPE = "ema"
FILTER_ALPHA = 0.9

# --- Debug ---
DEBUG_SIM = False

config = Config(
    # --- Client identification ---
    client_id=get_client_id(),

    server=server,
    inference=inference,

    # --- Robot controller ---
    controller=ControllerConfig(
        require_action_parts=True,
        action_parts=[
            ActionPartConfig(name="torso", mode="eef", dim=7),
            ActionPartConfig(name="head", mode="ignored", dim=2),
            ActionPartConfig(name="left_arm", mode="eef", dim=7),
            ActionPartConfig(name="left_gripper", mode="gripper", dim=1),
            ActionPartConfig(name="right_arm", mode="eef", dim=7),
            ActionPartConfig(name="right_gripper", mode="gripper", dim=1),
        ],
        type=CONTROLLER_TYPE,
        action_type=ACTION_TYPE,
        control_freq=CONTROL_FREQ,
        invert_gripper=INVERT_GRIPPER,
        eef_frame_remap=EEF_FRAME_REMAP,
        layout=ActionLayoutConfig(
            dim=layout_info.dim,
            quat_segments=layout_info.quat_segments,
            gripper_indices=layout_info.gripper_indices,
            no_filter_indices=layout_info.no_filter_indices,
            xyz_segments=layout_info.xyz_segments,
            jump_threshold=EEF_JUMP_THRESHOLD_M,
        ),
        use_cam_torso=USE_CAM_TORSO,
        eef_torso_mode="cartesian",
        cameras=["head_camera", "left_camera", "right_camera"],
        gripper_left_full_close_threshold=None,
        gripper_right_full_close_threshold=None,
    ),

    # --- Observation publishing ---
    observation=ObservationConfig(
        publish_rate=OBSERVATION_PUBLISH_RATE,
    ),

    # --- Action execution ---
    action=ActionConfig(
        async_mode=ASYNC_MODE,
        action_rate=PLAN_FREQ,
        # AsyncExecutor uses chunk_rate as the waypoint timestamp interval.
        chunk_rate=PLAN_FREQ,
        publish_rate=ACTION_PUBLISH_RATE,
        async_min_remaining=ASYNC_MIN_REMAINING,
        blend=BlendConfig(
            enabled=BLEND_ENABLED,
            curve=BLEND_CURVE,
            exp_k=BLEND_EXP_K,
        ),
        # This interpolation is waypoint -> dense controller publish stream.
        interpolation=InterpolationConfig(
            enabled=INTERPOLATION_ENABLED,
            class_=INTERPOLATION_CLASS,
            publish_rate=ACTION_PUBLISH_RATE,
            action_rate=PLAN_FREQ,
            quat_segments=layout_info.quat_segments,
        ),
        jump_detection=JumpDetectionConfig(
            mode=JUMP_DETECTION_MODE,
            threshold=EEF_JUMP_THRESHOLD_M,
            rotation_threshold_rad=EEF_ROTATION_JUMP_THRESHOLD_RAD,
        ),
        rtc=RTCConfig(
            include_anchor=True,
            inference_delay=INFERENCE_DELAY,
        ),
        max_chunk_frames=24,
    ),

    # --- Low-pass filter ---
    filter=FilterConfig(
        apply_to="rollout",
        enabled=FILTER_ENABLED,
        type=FILTER_TYPE,
        alpha=FILTER_ALPHA,
        ignore_indices=layout_info.gripper_indices,
    ),

    # --- Debug ---
    debug_sim=DEBUG_SIM,
)
