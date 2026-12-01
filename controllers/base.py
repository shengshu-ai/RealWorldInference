"""Core controller contract shared by physical robots and simulators."""

from typing import Any, Dict, Optional

from utils.message import Action, Observation


class BaseRobot:
    """Lifecycle, observations and per-step action execution.

    Adapters may need all configured cameras even when require_cameras=False;
    in that case they may return None until an observation is available. This
    option permits partial frames but does not synthesize missing data.
    """

    def __init__(self, config: Dict[str, Any], in_collect: bool = False):
        self.config = config
        self.in_collect = in_collect
        assert "action_type" in config, "action_type not set"
        assert config["action_type"] in ("qpos", "eef"), f"bad action_type: {config['action_type']!r}"
        self.action_type = config["action_type"]

    @property
    def supports_trajectory_reset(self) -> bool:
        """Controllers explicitly opt into execution through a reset trajectory."""
        return False

    def get_observation(self, *, require_cameras: bool = True) -> Optional[Observation]:
        """Return the current observation, or None when it is unavailable."""
        raise NotImplementedError

    def normalize_action(self, action: Action) -> Action:
        """Normalize a received model action before execution and observation."""
        return action

    def publish_action(self, action: Action) -> None:
        """Execute one action in the configured robot-specific layout."""
        raise NotImplementedError

    def start(self) -> None:
        """Start any resources owned by the controller."""

    def stop(self) -> None:
        """Stop any resources owned by the controller."""
