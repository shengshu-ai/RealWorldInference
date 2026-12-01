"""Policy session operations shared by direct WebSocket handlers."""

from __future__ import annotations

import numpy as np

from policy.policies import base_policy
from utils import message


class PolicyRuntime:
    """Own policy session operations without owning transport or model lifetime."""

    def __init__(self, policy: base_policy.BasePolicy):
        self.policy = policy

    def initialize_session(
        self, session_id: str, instruction: str,
    ) -> message.WireConfig:
        """Initialize a direct connection; reset failure rejects the handshake."""
        self.policy.set_session_id(session_id)
        self.policy.reset()
        self.policy.set_instruction(instruction)
        return self.policy.get_wire_config()

    def infer(
        self, observation: message.Observation, instruction: str | None = None,
    ) -> message.Action:
        """Run a regular observation; unsupported RL envelopes are rejected."""
        if "rl" in (observation.kwargs or {}):
            raise ValueError("Online RL observations are unsupported")
        if instruction is not None:
            observation.instruction = instruction
        self.policy.update_obs(observation)
        return coerce_action(self.policy.get_action())


def coerce_action(action: message.Action) -> message.Action:
    """Make ``action.action`` a numeric numpy array that any client can unpickle.

    Clients may not have torch installed, so torch-like tensors are converted
    here (without importing torch) and other payloads are rejected on the
    server with a readable error. The dtype is preserved.
    """
    if not isinstance(action, message.Action):
        raise TypeError(
            "policy.get_action() must return utils.message.Action, "
            f"got {type(action).__module__}.{type(action).__qualname__}"
        )
    value = action.action
    if all(hasattr(value, name) for name in ("detach", "cpu", "numpy")):
        value = value.detach().cpu().numpy()
    try:
        array = np.asarray(value)
    except Exception as exc:
        raise TypeError(
            "Action.action must be convertible to a numeric numpy array, "
            f"got {type(value).__module__}.{type(value).__qualname__}: {exc}"
        ) from exc
    if array.dtype.kind not in "biuf":
        raise TypeError(
            "Action.action must have a bool, integer or float dtype, "
            f"got dtype {array.dtype} from "
            f"{type(action.action).__module__}.{type(action.action).__qualname__}"
        )
    action.action = array
    return action


def attach_observation_metadata(
    action: message.Action, observation: message.Observation,
) -> None:
    """Preserve policy timestamps and echo the request's RTC correlation fields."""
    if action.timestamp is None:
        action.timestamp = observation.timestamp
    action.kwargs = dict(action.kwargs or {})
    for key in ("obs_send_timestamp", "obs_step", "capture_timestamp"):
        value = (observation.kwargs or {}).get(key)
        if value is not None:
            action.kwargs[key] = value
