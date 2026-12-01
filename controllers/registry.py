"""Resolve a hardware or simulation controller without loading other SDKs."""

from controllers import hardware, simulation

HARDWARE_CONTROLLERS = frozenset(("astribot_s1", "piper"))


def get_controller(name: str, **overrides):
    if name in HARDWARE_CONTROLLERS:
        return hardware.get_controller(name, **overrides)
    if name in simulation.available():
        # debug_sim only applies to physical robots.
        overrides.pop("debug_sim", None)
        return simulation.get_controller(name, **overrides)
    raise ValueError(f"Unsupported controller: {name!r}")
