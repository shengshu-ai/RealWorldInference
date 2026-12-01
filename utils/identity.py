"""Helpers for deriving stable robot/client identity."""

from pathlib import Path


def get_client_id(fallback: str = "robot_1") -> str:
    try:
        machine_id = Path("/etc/machine-id").read_text(encoding="utf-8").strip()
    except OSError:
        return fallback
    return machine_id or fallback
