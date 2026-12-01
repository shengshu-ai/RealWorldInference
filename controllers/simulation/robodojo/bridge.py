"""Forward RoboDojo (XPolicyLab) policy calls to an RWI direct policy server."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from controllers.simulation.common.policy_client import SyncPolicyClient
from utils.logging_utils import setup_logger
from utils.message import Observation, WireConfig
from utils.observation_buffer import ObservationBuffer

logger = setup_logger("RoboDojoBridge")

DEFAULT_VIEW_MAP = {
    "cam_head": "cam_high",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}

_SUPPORTED_ENV_CFGS = frozenset(("arx_x5",))
_STATE_LAYOUTS = {
    "joint": (
        ("left_arm_joint_state", 6),
        ("left_ee_joint_state", 1),
        ("right_arm_joint_state", 6),
        ("right_ee_joint_state", 1),
    ),
}
_ACTION_LAYOUTS = {
    "ee": (
        ("left_ee_pose", 7),
        ("left_ee_joint_state", 1),
        ("right_ee_pose", 7),
        ("right_ee_joint_state", 1),
    ),
    "joint": _STATE_LAYOUTS["joint"],
}


# ---------------------------------------------------------------------------
# Pure converters
# ---------------------------------------------------------------------------

def load_view_map(
    value: Mapping[str, str] | str | PathLike[str] | None,
) -> dict[str, str]:
    """Load a source-camera to policy-view mapping from a mapping or JSON/YAML."""
    if value is None:
        result: Any = DEFAULT_VIEW_MAP
    elif isinstance(value, Mapping):
        result = value
    elif isinstance(value, (str, PathLike)):
        text_or_path = str(value)
        path = Path(text_or_path).expanduser()
        if path.is_file():
            with path.open("r", encoding="utf-8") as stream:
                result = yaml.safe_load(stream)
        else:
            try:
                result = json.loads(text_or_path)
            except json.JSONDecodeError:
                result = yaml.safe_load(text_or_path)
    else:
        raise TypeError("view_map must be a mapping, JSON/YAML string, path, or None")

    if not isinstance(result, Mapping) or not result:
        raise ValueError("view_map must be a non-empty mapping")

    normalized: dict[str, str] = {}
    for source, target in result.items():
        if not isinstance(source, str) or not source:
            raise ValueError("view_map source camera names must be non-empty strings")
        if not isinstance(target, str) or not target:
            raise ValueError("view_map target view names must be non-empty strings")
        if target in normalized.values():
            raise ValueError(f"view_map target view {target!r} is duplicated")
        normalized[source] = target
    return normalized


def observation_from_robodojo(
    obs: Mapping[str, Any],
    view_map: Mapping[str, str] | str | PathLike[str] | None = None,
    action_type: str = "ee",
) -> Observation:
    """Convert an already-decoded RoboDojo observation to an RWI Observation."""
    if not isinstance(obs, Mapping):
        raise TypeError(f"observation must be a mapping, got {type(obs).__name__}")
    vision = obs.get("vision")
    if not isinstance(vision, Mapping):
        raise ValueError("observation must contain a 'vision' mapping")

    images: dict[str, Any] = {}
    for source, target in load_view_map(view_map).items():
        camera = vision.get(source)
        if not isinstance(camera, Mapping):
            raise ValueError(f"observation vision is missing camera {source!r}")
        if "color" not in camera:
            raise ValueError(f"observation camera {source!r} is missing 'color'")
        images[target] = camera["color"]

    state = obs.get("state")
    if not isinstance(state, Mapping):
        raise TypeError("observation 'state' must be a mapping")
    packed_state = state_from_robodojo(state, action_type)
    instruction = obs.get("instruction")
    if instruction is not None and not isinstance(instruction, str):
        raise TypeError("observation 'instruction' must be a string or None")

    return Observation(images=images, state=packed_state, instruction=instruction)


def _state_field(state: Mapping[str, Any], name: str, width: int) -> np.ndarray:
    if name not in state:
        raise ValueError(f"observation state is missing {name!r}")
    value = np.asarray(state[name], dtype=np.float32)
    if value.shape != (width,):
        raise ValueError(
            f"observation state {name!r} must have shape ({width},), got {value.shape}"
        )
    if not np.isfinite(value).all():
        raise ValueError(f"observation state {name!r} contains non-finite values")
    return value


def state_from_robodojo(state: Mapping[str, Any], action_type: str) -> np.ndarray:
    """Pack dual-arm ARX X5 state into the policy-side vector.

    ``joint``: left qpos6 + gripper, right qpos6 + gripper (14 values).
    ``ee``: per arm ``[x, y, z, qx, qy, qz, qw, gripper]`` (16 values).
    RoboDojo stores EE quaternions as wxyz; the policy side uses xyzw.
    """
    if action_type == "joint":
        return np.concatenate(
            [_state_field(state, name, width) for name, width in _STATE_LAYOUTS["joint"]]
        )
    if action_type != "ee":
        raise ValueError("action_type must be either 'ee' or 'joint'")

    parts = []
    for side in ("left", "right"):
        pose = _state_field(state, f"{side}_ee_pose", 7)
        # [xyz, qw, qx, qy, qz] -> [xyz, qx, qy, qz, qw]
        parts.append(pose[[0, 1, 2, 4, 5, 6, 3]])
        parts.append(_state_field(state, f"{side}_ee_joint_state", 1))
    return np.concatenate(parts)


def actions_to_robodojo(action: Any, action_type: str) -> list[dict[str, np.ndarray]]:
    """Validate and split a policy action chunk into RoboDojo dictionaries."""
    if action_type not in _ACTION_LAYOUTS:
        raise ValueError("action_type must be either 'ee' or 'joint'")
    if not isinstance(action, np.ndarray):
        raise TypeError("policy Action.action must be a numpy.ndarray")
    if not np.issubdtype(action.dtype, np.floating):
        raise TypeError(f"policy action dtype must be floating, got {action.dtype}")
    if action.ndim == 1:
        chunk = action[np.newaxis, :]
    elif action.ndim == 2:
        chunk = action
    else:
        raise ValueError(f"policy action must have shape (D,) or (N,D), got {action.shape}")
    if chunk.shape[0] == 0:
        raise ValueError("policy action chunk must contain at least one action")
    if not np.isfinite(chunk).all():
        raise ValueError("policy action contains non-finite values")

    layout = _ACTION_LAYOUTS[action_type]
    expected_dim = sum(width for _, width in layout)
    if chunk.shape[1] != expected_dim:
        raise ValueError(
            f"{action_type} action last dimension must be {expected_dim}, got {chunk.shape[1]}"
        )

    result: list[dict[str, np.ndarray]] = []
    for row in chunk:
        offset = 0
        item: dict[str, np.ndarray] = {}
        for name, width in layout:
            value = row[offset: offset + width].copy()
            if action_type == "ee" and name.endswith("_ee_pose"):
                # Policy outputs xyzw; RoboDojo controllers expect wxyz.
                value = value[[0, 1, 2, 6, 3, 4, 5]]
            item[name] = value
            offset += width
        result.append(item)
    return result


# ---------------------------------------------------------------------------
# XPolicyLab model adapters
# ---------------------------------------------------------------------------

class RoboDojoBridge:
    """XPolicyLab model interface that forwards to one RWI policy server.

    The XPolicyLab ``PolicyServer`` calls ``reset()`` at the start of every
    episode, then ``update_obs(obs)`` / ``get_action()``. ``reset()`` ends the
    current RWI session; the next ``update_obs`` opens a new one (which resets
    the policy) with the instruction carried by that observation.

    Only ``get_action()`` sends a request to the policy server, using the most
    recent observation. RoboDojo's deploy adapters (e.g. ``demo_policy``) call
    ``update_obs`` once before the first request and then once after every
    executed action, so each ``update_obs`` after the first in a session counts
    as one action step for the session WireConfig image history, exactly like
    the simulation executor: ``video_action_rate`` selects which post-action
    frames are stored and ``video_length`` bounds the stacked history.
    """

    def __init__(
        self,
        policy_url: Optional[str] = None,
        *,
        action_type: str = "ee",
        env_cfg: str = "arx_x5",
        view_map: Mapping[str, str] | str | PathLike[str] | None = None,
        client: Optional[SyncPolicyClient] = None,
    ) -> None:
        if action_type not in _ACTION_LAYOUTS:
            raise ValueError("action_type must be either 'ee' or 'joint'")
        if env_cfg not in _SUPPORTED_ENV_CFGS:
            raise ValueError(f"unsupported env_cfg {env_cfg!r}; this bridge supports arx_x5")
        if client is None:
            if not policy_url:
                raise ValueError("policy_url is required when client is not supplied")
            client = SyncPolicyClient(policy_url)
        self.client = client
        self.policy_url = client.url
        self.action_type = action_type
        self.env_cfg = env_cfg
        self.view_map = load_view_map(view_map)
        self.observation_buffer = ObservationBuffer()
        self.wire_config: Optional[WireConfig] = None
        self._connected = False
        self._pending: Optional[Observation] = None
        self._observed = False
        self._closed = False
        self._steps_since_request = 0
        self._frame_lag_steps = 0
        self._warned_chunk_rates: set[tuple[int, int]] = set()

    @property
    def frame_lag_steps(self) -> int:
        """Steps the newest image in the last request trailed its state."""
        return self._frame_lag_steps

    def reset(self) -> None:
        """End the current session; the next observation starts a fresh one."""
        self.client.close()
        self._connected = False
        self._pending = None
        self._observed = False
        self._steps_since_request = 0
        self._frame_lag_steps = 0
        self.observation_buffer.reset()

    def update_obs(self, obs: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("bridge is closed")
        observation = observation_from_robodojo(obs, self.view_map, self.action_type)
        if not self._connected:
            self.wire_config = self.client.connect(observation.instruction or "")
            self.observation_buffer.configure(self.wire_config)
            self._connected = True
            logger.info(
                "Policy session %s opened at %s (instruction=%r)",
                self.client.session_id, self.policy_url, observation.instruction,
            )
        elif self._observed:
            # Observation after one executed action.
            self._steps_since_request += 1
            buffer = self.observation_buffer
            if buffer.enabled and buffer.should_capture_after_action():
                buffer.record_after_action(observation)
        self._observed = True
        self._pending = observation

    def _prepare(self, obs: Observation) -> Observation:
        buffer = self.observation_buffer
        steps, self._steps_since_request = self._steps_since_request, 0
        if buffer.enabled:
            self._frame_lag_steps = buffer.newest_frame_lag() if obs.images else 0
            self._warn_if_history_lags(steps)
            buffer.seed(obs)
            obs.images = buffer.to_images()
        else:
            self._frame_lag_steps = 0
            obs.images = buffer.prepare_current_images(obs.images)
        obs.image_format = buffer.image_format
        obs.jpeg_quality = buffer.jpeg_quality
        return obs

    def _warn_if_history_lags(self, steps: int) -> None:
        # History frames stay evenly spaced by design; only make the lag visible.
        rate = self.observation_buffer.video_action_rate
        lag = self._frame_lag_steps
        key = (steps, rate)
        if rate <= 1 or steps % rate == 0 or lag == 0 or key in self._warned_chunk_rates:
            return
        self._warned_chunk_rates.add(key)
        logger.warning(
            "Executed chunk length %d is not a multiple of video_action_rate %d, "
            "so the newest image sent with this request is %d step(s) older "
            "than the state (the lag can change from chunk to chunk); use a chunk "
            "length that is a multiple of %d if your model expects the newest "
            "frame to match the state.",
            steps, rate, lag, rate,
        )

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if self._pending is None:
            raise RuntimeError("get_action() called before update_obs()")
        obs, self._pending = self._prepare(self._pending), None
        action = self.client.infer(obs)
        return actions_to_robodojo(np.asarray(action.action), self.action_type)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pending = None
        self._connected = False
        self.client.close()


class RoboDojoBatchBridge:
    """Route vectorized RoboDojo environments to independent bridges by env_idx.

    Each environment needs its own RWI session, and a ``DirectPolicyServer``
    serves one session at a time, so every bridge must point at a distinct
    policy server (see ``ws_server --policy-url``).
    """

    def __init__(self, bridges: Sequence[RoboDojoBridge]) -> None:
        if not bridges:
            raise ValueError("RoboDojoBatchBridge requires at least one bridge")
        self._bridges = tuple(bridges)

    @property
    def bridges(self) -> tuple[RoboDojoBridge, ...]:
        return self._bridges

    def _validate_indices(self, indices: Sequence[int]) -> None:
        if any(
            not isinstance(index, int) or not 0 <= index < len(self._bridges)
            for index in indices
        ):
            raise ValueError("env_idx must identify a configured environment")
        if len(indices) != len(set(indices)):
            raise ValueError("duplicate env_idx in batch")

    def update_obs_batch(self, obs: Sequence[Mapping[str, Any]]) -> None:
        """Update each environment by identity, not its position in the batch."""
        self._validate_indices([item["env_idx"] for item in obs])
        for item in obs:
            self._bridges[item["env_idx"]].update_obs(item)

    def get_action_batch(self, env_idx_list: Sequence[int]) -> list[list[dict[str, np.ndarray]]]:
        """Request one action chunk per environment, in the requested order."""
        self._validate_indices(env_idx_list)
        actions = [self._bridges[index].get_action() for index in env_idx_list]
        if len({len(chunk) for chunk in actions}) > 1:
            raise ValueError("batch environments returned different action chunk lengths")
        return actions

    def reset(self) -> None:
        """Start a fresh session for every environment in the next episode batch."""
        for bridge in self._bridges:
            bridge.reset()

    def close(self) -> None:
        for bridge in self._bridges:
            bridge.close()
