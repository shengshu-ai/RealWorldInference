"""Synchronous action-chunk executor for simulators."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Set, Tuple

import numpy as np

from utils.logging_utils import setup_logger
from utils.message import Action, Observation, WireConfig
from utils.observation_buffer import ObservationBuffer

logger = setup_logger("SimExecutor")


class ActionContractError(ValueError):
    """The policy's action shape does not match the simulator's action layout.

    Every later episode would fail the same way, so the worker stops at once.
    """


class SimExecutor:
    """Publish an action chunk row by row, stopping as soon as the episode ends.

    Simulators advance one control step per ``publish_action`` call, so there
    is no wall-clock pacing, interpolation or filtering here. The executor owns
    the observation history requested by the policy's WireConfig.
    """

    def __init__(
        self,
        controller: Any,
        *,
        action_dim: Optional[int] = None,
        observation: Optional[Dict[str, Any]] = None,
        wire_config: Optional[WireConfig] = None,
    ):
        self.controller = controller
        self.action_dim = action_dim
        self._observation_overrides = dict(observation or {})
        self.observation_buffer = ObservationBuffer.from_config(
            {"observation": self._observation_overrides}, wire_config,
        )
        self.on_action_step: Optional[Callable[[Observation], None]] = None
        self.steps_executed = 0
        self._frame_lag_steps = 0
        self._warned_chunk_rates: Set[Tuple[int, int]] = set()

    @property
    def frame_lag_steps(self) -> int:
        """Steps the newest image in the last prepared request trailed its state."""
        return self._frame_lag_steps

    def apply_wire_config(self, wire_config: WireConfig) -> None:
        """Adopt a session WireConfig; explicit observation overrides still win."""
        merged = WireConfig.from_dict({**wire_config.to_dict(), **self._observation_overrides})
        self.observation_buffer.configure(merged)

    def reset(self) -> None:
        self.observation_buffer.reset()
        self.steps_executed = 0
        self._frame_lag_steps = 0

    def prepare_obs(self, obs: Observation) -> Observation:
        """Apply observation history and wire encoding before sending."""
        if self.observation_buffer.enabled:
            self._frame_lag_steps = (
                self.observation_buffer.newest_frame_lag() if obs.images else 0
            )
            self.observation_buffer.seed(obs)
            obs.images = self.observation_buffer.to_images()
        else:
            self._frame_lag_steps = 0
            obs.images = self.observation_buffer.prepare_current_images(obs.images)
        obs.image_format = self.observation_buffer.image_format
        obs.jpeg_quality = self.observation_buffer.jpeg_quality
        return obs

    def execute(self, action: Action) -> int:
        """Execute rows of ``action.action`` until done; return rows executed."""
        chunk = np.asarray(action.action, dtype=np.float64)
        if chunk.ndim == 1:
            chunk = chunk[np.newaxis, :]
        if chunk.ndim != 2 or chunk.shape[0] == 0:
            raise ActionContractError(
                f"action chunk must be [N, D] with N > 0, got {chunk.shape}")
        if self.action_dim is not None and chunk.shape[1] != self.action_dim:
            raise ActionContractError(
                f"action dim {chunk.shape[1]} does not match controller dim {self.action_dim}"
            )
        if not np.all(np.isfinite(chunk)):
            raise ValueError("action chunk contains non-finite values")

        executed = 0
        for row in chunk:
            if self.controller.is_episode_done():
                break
            self.controller.publish_action(Action(action=row, timestamp=action.timestamp))
            executed += 1
            self.steps_executed += 1
            self._on_action_step()
        self._warn_if_history_lags(executed)
        return executed

    def _warn_if_history_lags(self, executed: int) -> None:
        # History frames stay evenly spaced by design; only make the lag visible.
        buffer = self.observation_buffer
        rate = buffer.video_action_rate
        if not buffer.enabled or rate <= 1 or executed % rate == 0:
            return
        if self.controller.is_episode_done():
            return
        lag = buffer.newest_frame_lag()
        key = (executed, rate)
        if lag == 0 or key in self._warned_chunk_rates:
            return
        self._warned_chunk_rates.add(key)
        logger.warning(
            "Executed chunk length %d is not a multiple of video_action_rate %d, "
            "so the newest image sent with the next request is %d step(s) older "
            "than the state (the lag can change from chunk to chunk); use a chunk "
            "length that is a multiple of %d if your model expects the newest "
            "frame to match the state.",
            executed, rate, lag, rate,
        )

    def _on_action_step(self) -> None:
        capture = (
            self.observation_buffer.enabled
            and self.observation_buffer.should_capture_after_action()
        )
        if not capture and self.on_action_step is None:
            return
        obs = self.controller.get_observation(require_cameras=True)
        if obs is None:
            return
        if capture:
            self.observation_buffer.record_after_action(obs)
        if self.on_action_step is not None:
            self.on_action_step(obs)
