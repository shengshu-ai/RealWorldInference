from __future__ import annotations

import os
import importlib
from typing import TYPE_CHECKING, Dict, Any, Type, Optional

import yaml

from utils.config_helpers import expand_env_vars

if TYPE_CHECKING:
    from controllers.hardware.controller import HardwareRobot

robots: Dict[str, Type[HardwareRobot]] = {}


def _load_single_controller(name: str) -> Optional[Type[HardwareRobot]]:
    """Load the controller named by its hardware directory.

    Importing controllers on demand keeps their SDK dependencies isolated.
    Return the controller class, or None if the controller is unavailable.
    """
    # Reuse the class registered by an earlier lookup.
    if name in robots:
        return robots[name]
    package_name = __name__

    # Import only the requested controller module.
    module_name = f"{package_name}.{name}.controller"
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        # Only treat the requested controller package/module as missing.
        # Missing dependencies inside an existing controller should surface with
        # their real traceback instead of being reported as "Controller not found".
        if exc.name == module_name or module_name.startswith(f"{exc.name}."):
            return None
        raise

    from controllers.hardware.controller import HardwareRobot

    # Find controller classes without importing other SDKs.
    def _all_subclasses(cls):
        result = set(cls.__subclasses__())
        for sub in list(result):
            result.update(_all_subclasses(sub))
        return result

    for cls in _all_subclasses(HardwareRobot):
        if cls.__module__ == module_name:
            robots[name] = cls
            return cls

    return None


def get_config(name: str) -> Dict[str, Any]:
    """Read the configuration from the named controller's hardware directory."""
    base_dir = os.path.dirname(__file__)
    config_path = os.path.join(base_dir, name, "config.yaml")
    with open(config_path, "r") as f:
        return expand_env_vars(yaml.safe_load(f))




def get_controller(name: str, in_collect: bool = False, **overrides) -> HardwareRobot:
    """Create the controller named by its hardware directory.

    Keyword overrides such as debug_sim=True take precedence over hardware
    configuration values.
    """
    robot_cls = _load_single_controller(name)
    if robot_cls is None:
        raise ValueError(f"Controller {name} not found")

    config = get_config(name)
    config.update(overrides)
    return robot_cls(config=config, in_collect=in_collect)
