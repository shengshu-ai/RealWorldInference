"""Configuration schema using dataclasses for type safety and IDE support.

These dataclasses define configuration structure and shared defaults. Robot
config files explicitly select the behavior needed by each deployment.
"""

import os
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any


@dataclass
class ServerConfig:
    """Direct policy WebSocket endpoint."""
    url: str
    insecure: bool = False
    backend: str = "direct"
    inference_timeout: float = 120.0


@dataclass
class ActionLayoutConfig:
    """Robot action-space layout descriptor.

    Built from a ``RobotProfile`` via ``get_eef_layout_info()`` /
    ``get_qpos_layout_info()`` and forwarded to the executor.  Lets multiple
    robots with different action layouts
    share the same executor code.
    """
    dim: int
    quat_segments: Optional[List] = None  # None for qpos / rot6d
    gripper_indices: Optional[List[int]] = None
    no_filter_indices: Optional[List[int]] = None
    xyz_segments: Optional[List] = None  # EEF cartesian triplets, used by jump detection
    jump_threshold: float = 0.0  # m for EEF, rad for qpos; from RobotProfile


@dataclass(frozen=True)
class ActionPartConfig:
    """One ordered controller-facing action field."""

    name: str
    mode: str
    dim: int


@dataclass
class ControllerConfig:
    """Robot controller configuration."""
    type: str
    action_type: str  # "qpos" or "eef"
    control_freq: int
    layout: ActionLayoutConfig
    action_parts: Optional[List[ActionPartConfig]] = None
    require_action_parts: bool = False
    eef_torso_mode: str = "cartesian"  # "cartesian" (25D) or "qpos" (mixed 22D)
    eef_frame_remap: Optional[bool] = None  # None uses the robot hardware default.
    invert_gripper: bool = False  # Map policy 0..100 to SDK 100..0 in EEF mode
    cameras: Optional[List[str]] = None  # None → controller uses its own default (["head_camera"])
    use_cam_torso: bool = False           # when True, torso_camera is appended automatically
    binary_gripper: bool = False
    left_gripper_close_offset_m: float = 0.0
    right_gripper_close_offset_m: float = 0.0
    # EEF outgoing SDK units: 0=open, 100=closed; >= threshold snaps to 100.
    # Each side is independent; None disables that side.
    gripper_left_full_close_threshold: Optional[float] = None
    gripper_right_full_close_threshold: Optional[float] = None


@dataclass
class ObservationConfig:
    """Observation publishing and on-wire encoding configuration.

    ``publish_rate`` controls how often the agent samples observations.
    The remaining fields mirror ``utils.message.WireConfig`` and are used to
    initialize the executor's ``ObservationBuffer`` (frame stacking + image
    encoding). The policy may supply overrides during the direct handshake.
    """
    publish_rate: int
    video_action_rate: int = 1
    video_length: int = 1
    image_format: str = "jpeg"
    jpeg_quality: int = 95


@dataclass
class InterpolationConfig:
    """Action interpolation configuration."""
    enabled: bool
    class_: str  # "EefInterpolation", "TimeBasedInterpolation", etc.
    publish_rate: int
    action_rate: int
    quat_segments: Optional[List] = None  # from RobotProfile.get_eef_layout_info()


@dataclass
class RTCConfig:
    """RTC future constraint length and anchor option."""
    inference_delay: int
    include_anchor: bool = False  # Use anchor_then_future_v1 when the policy supports it.


@dataclass
class BlendConfig:
    """AsyncExecutor waypoint-buffer blend configuration.

    This is used when a new policy action chunk overlaps existing buffered
    waypoints. It is distinct from action interpolation, which densifies
    waypoints for controller publish. Blend method is inferred from the action
    layout: quaternion segments use SLERP and all other dimensions use linear
    interpolation. Dimensions in ``ignore_indices`` switch directly to the new
    action instead of being blended.
    """
    enabled: bool
    curve: str = "linear"
    exp_k: float = 2.7
    ignore_indices: Optional[List[int]] = None


@dataclass
class JumpDetectionConfig:
    """AsyncExecutor dense jump handling configuration."""
    mode: str = "error"  # "error" keeps legacy fatal behavior; "interpolate" adds dense steps
    threshold: Optional[float] = None  # fallback: controller.layout.jump_threshold
    # Shortest EEF quaternion rotation per waypoint, in radians; None disables.
    rotation_threshold_rad: Optional[float] = None


@dataclass
class ActionConfig:
    """AsyncExecutor configuration; async_mode selects sync, async, or rtc."""
    action_rate: int
    publish_rate: int
    interpolation: InterpolationConfig
    rtc: Optional[RTCConfig] = None
    async_mode: str = "async"
    chunk_rate: Optional[float] = None
    async_min_remaining: int = 3
    max_chunk_frames: Optional[int] = 24  # None accepts the complete incoming chunk.
    blend: Optional[BlendConfig] = None
    jump_detection: Optional[JumpDetectionConfig] = None


@dataclass
class FilterConfig:
    """EMA configuration for policy waypoints."""
    enabled: bool = True
    type: str = "ema"
    alpha: Optional[float] = None  # None uses the executor default of 0.7.
    ignore_indices: Optional[List[int]] = None  # from RobotProfile.get_*_layout_info()
    apply_to: str = "rollout"


@dataclass
class InferenceConfig:
    """Local run settings used by direct policy communication."""
    instruction: str


@dataclass
class RuntimeConfig:
    """Optional local process log."""
    log_file: Optional[str] = None


@dataclass
class Config:
    """Complete robot configuration.

    This is the top-level configuration object that gets converted to dict
    and passed to the agent/executor system.
    """
    client_id: str
    server: ServerConfig
    controller: ControllerConfig
    observation: ObservationConfig
    action: ActionConfig
    filter: FilterConfig
    debug_sim: bool
    inference: InferenceConfig
    runtime: Optional[RuntimeConfig] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for agent.py consumption.

        Recursively converts all dataclasses to dicts, handling the special
        case of 'class_' -> 'class' renaming for interpolation config.
        """
        result = asdict(self)

        # Rename class_ to class in interpolation config
        if 'action' in result and 'interpolation' in result['action']:
            interp = result['action']['interpolation']
            if 'class_' in interp:
                interp['class'] = interp.pop('class_')

        return result


def direct_settings() -> tuple[ServerConfig, InferenceConfig]:
    """Read the transport endpoint and the required session instruction."""
    instruction = os.environ.get("RWI_INSTRUCTION", "").strip()
    if not instruction:
        raise ValueError("Set RWI_INSTRUCTION before starting the robot slave")
    url = os.environ.get("RWI_POLICY_URL", "ws://127.0.0.1:8765")
    return ServerConfig(url=url), InferenceConfig(instruction=instruction)
