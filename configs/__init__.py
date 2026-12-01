"""Configuration loading utilities for Python-based configs."""

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict

def load_py_config(config_path: str) -> Dict[str, Any]:
    """Load a Python config file and extract the 'config' variable.

    The config file must define a top-level variable named 'config' which
    should be a Config dataclass instance.

    Args:
        config_path: Path to .py config file

    Returns:
        Config dict (from config.to_dict())

    Raises:
        ValueError: If config file doesn't define 'config' variable
        TypeError: If 'config' is not a Config dataclass or dict

    Example:
        >>> cfg = load_py_config("configs/robots/astribot_s1/eef_rtc.py")
        >>> print(cfg["client_id"])
        "astribot_s1_eef"
    """
    config_path = Path(config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Load module from file
    spec = importlib.util.spec_from_file_location("_config_module", config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load config from {config_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["_config_module"] = module
    spec.loader.exec_module(module)

    # Extract 'config' variable
    if not hasattr(module, "config"):
        raise ValueError(
            f"Config file {config_path} must define a 'config' variable. "
            f"Available variables: {[k for k in dir(module) if not k.startswith('_')]}"
        )

    config_obj = module.config

    # Convert to dict if it's a dataclass
    if hasattr(config_obj, "to_dict"):
        return config_obj.to_dict()
    elif isinstance(config_obj, dict):
        return config_obj
    else:
        raise TypeError(
            f"'config' must be a Config dataclass or dict, got {type(config_obj)}"
        )
