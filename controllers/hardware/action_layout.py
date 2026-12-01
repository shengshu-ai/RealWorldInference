"""Validate configured controller-facing action layouts."""

import importlib


_ROBOTS_WITH_LAYOUTS = frozenset(("astribot_s1", "piper"))


def validate_action_layout(controller_config: dict) -> int | None:
    """Validate ordered per-part modes before a real robot is initialized.

    Returns the expected action dimension, or None for other controller types.
    """
    robot = controller_config.get("type")
    if robot not in _ROBOTS_WITH_LAYOUTS:
        return None
    raw_parts = controller_config.get("action_parts")
    if raw_parts is None:
        if controller_config.get("require_action_parts", False):
            raise ValueError(f"{robot}: controller.action_parts is required")
        return None
    if not isinstance(raw_parts, (list, tuple)) or not raw_parts:
        raise ValueError(f"{robot}: controller.action_parts must be a non-empty list")
    parts = []
    for part in raw_parts:
        if not isinstance(part, dict):
            raise ValueError(f"{robot}: each action part must be a mapping")
        name, mode, dim = part.get("name"), part.get("mode"), part.get("dim")
        if not isinstance(name, str) or not name or not isinstance(mode, str) or not mode:
            raise ValueError(f"{robot}: action part requires a name and mode")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"{robot}: invalid dimension for action part {name!r}: {dim!r}")
        parts.append((name, mode, dim))
    if len({part[0] for part in parts}) != len(parts):
        raise ValueError(f"{robot}: action part names must be unique")
    configured_dim = (controller_config.get("layout") or {}).get("dim")
    expected_dim = sum(part[2] for part in parts)
    if configured_dim != expected_dim:
        raise ValueError(
            f"{robot}: action parts total {expected_dim} dimensions, "
            f"but controller.layout.dim is {configured_dim!r}"
        )
    profile = importlib.import_module(f"controllers.hardware.{robot}.profile")
    action_type = controller_config.get("action_type")
    torso_mode = controller_config.get("eef_torso_mode", "cartesian")
    for supported_type, supported_torso_mode, supported_parts in profile.SUPPORTED_ACTION_LAYOUTS:
        if (
            action_type == supported_type
            and (supported_torso_mode is None or torso_mode == supported_torso_mode)
            and tuple(parts) == supported_parts
        ):
            return expected_dim
    raise ValueError(
        f"{robot}: unsupported ordered action combination {parts!r} "
        f"for action_type={action_type!r}, eef_torso_mode={torso_mode!r}"
    )
