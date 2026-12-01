"""Simulator controllers loaded on demand by directory name."""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any, Dict, Optional, Type

import yaml

from utils.config_helpers import expand_env_vars

if TYPE_CHECKING:
    from controllers.simulation.controller import SimulationRobot

robots: Dict[str, Type["SimulationRobot"]] = {}

# Directories under controllers/simulation that are not controllers.
_NON_CONTROLLER_DIRS = frozenset(("common",))


def available() -> list:
    """Return simulator names that ship a controller module."""
    base_dir = os.path.dirname(__file__)
    return sorted(
        name for name in os.listdir(base_dir)
        if name not in _NON_CONTROLLER_DIRS
        and os.path.isfile(os.path.join(base_dir, name, "controller.py"))
    )


def _load_single_controller(name: str) -> Optional[Type["SimulationRobot"]]:
    """Import only the requested simulator so other simulators' SDKs stay unloaded."""
    if name in robots:
        return robots[name]
    module_name = f"{__name__}.{name}.controller"
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        # Missing dependencies inside an existing controller keep their traceback.
        if exc.name == module_name or module_name.startswith(f"{exc.name}."):
            return None
        raise

    from controllers.simulation.controller import SimulationRobot

    def _all_subclasses(cls):
        result = set(cls.__subclasses__())
        for sub in list(result):
            result.update(_all_subclasses(sub))
        return result

    for cls in _all_subclasses(SimulationRobot):
        if cls.__module__ == module_name:
            robots[name] = cls
            return cls
    return None


def get_config(name: str) -> Dict[str, Any]:
    """Read ``controllers/simulation/<name>/config.yaml`` with ${ENV} expansion."""
    config_path = os.path.join(os.path.dirname(__file__), name, "config.yaml")
    with open(config_path, "r") as f:
        return expand_env_vars(yaml.safe_load(f) or {})


def get_controller(name: str, in_collect: bool = False, **overrides) -> "SimulationRobot":
    """Create a simulator controller; keyword overrides win over config.yaml."""
    robot_cls = _load_single_controller(name)
    if robot_cls is None:
        raise ValueError(f"Simulation controller {name!r} not found")
    config = get_config(name)
    config.update(overrides)
    return robot_cls(config=config, in_collect=in_collect)
