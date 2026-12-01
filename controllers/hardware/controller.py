"""Physical robot controller with an optional reset operation."""

from controllers.base import BaseRobot


class HardwareRobot(BaseRobot):
    """Core controller with robot-specific reset support."""

    def reset(self):
        """Optionally move a robot to its configured reset position."""
        raise NotImplementedError("reset method must be implemented by subclass")
