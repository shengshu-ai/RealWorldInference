"""MUJOCO_EGL_DEVICE_ID mapping between robosuite's import check and EGL runtime."""

from __future__ import annotations

import os
from typing import MutableMapping, Optional, Tuple


def robosuite_egl_device_ids(
    environ: Optional[MutableMapping[str, str]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(import_device_id, runtime_device_id)`` for MUJOCO_EGL_DEVICE_ID.

    At import time robosuite validates MUJOCO_EGL_DEVICE_ID against the
    *physical* GPU ids listed in CUDA_VISIBLE_DEVICES. Its EGL context later
    enumerates only the visible devices and therefore needs the *logical*
    ordinal. Workers typically run with ``CUDA_VISIBLE_DEVICES=<gpu>
    MUJOCO_EGL_DEVICE_ID=0``, which is the right runtime value but fails the
    import check whenever ``<gpu> != 0``. This converts between the two
    interpretations without changing the worker's CUDA isolation.

    When CUDA_VISIBLE_DEVICES is unset or not a plain list of integer ids
    (e.g. GPU UUIDs) the requested value is returned unchanged for both.
    """
    env = os.environ if environ is None else environ
    requested = env.get("MUJOCO_EGL_DEVICE_ID")
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return requested, requested

    physical = [device.strip() for device in visible.split(",")]
    if not physical or any(not device.isdigit() for device in physical):
        return requested, requested

    if requested is None:
        return None, "0"
    if requested in physical:
        return requested, str(physical.index(requested))
    if requested.isdigit():
        logical = int(requested)
        if 0 <= logical < len(physical):
            return physical[logical], requested
    return requested, requested


def set_egl_device(
    device_id: Optional[str],
    environ: Optional[MutableMapping[str, str]] = None,
) -> None:
    """Set MUJOCO_EGL_DEVICE_ID, or remove it when ``device_id`` is None."""
    env = os.environ if environ is None else environ
    if device_id is None:
        env.pop("MUJOCO_EGL_DEVICE_ID", None)
    else:
        env["MUJOCO_EGL_DEVICE_ID"] = device_id
