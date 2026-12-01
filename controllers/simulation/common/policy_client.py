"""Blocking client for the direct policy WebSocket protocol (v1).

Simulators step synchronously, so evaluation workers use this small blocking
client instead of the asynchronous ``slave.communication.DirectClient``. The
wire protocol is identical: ``hello`` -> ``ready`` (with ``wire_config``), then
serial ``infer`` header + pickled Observation -> ``action`` header + pickled
Action. The policy server resets the policy on every ``hello``, so workers open
one connection per episode.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Optional

from utils.logging_utils import setup_logger
from utils.message import Action, Observation, WireConfig

logger = setup_logger("SimPolicyClient")

PROTOCOL_VERSION = 1


class PolicyError(RuntimeError):
    """The policy server reported an error for the current session."""


class SyncPolicyClient:
    """One blocking policy session per episode."""

    def __init__(
        self,
        url: str,
        *,
        inference_timeout: float = 600.0,
        connect_timeout: float = 30.0,
        connect_retries: int = 60,
        reconnect_retries: int = 6,
        retry_interval: float = 5.0,
        max_frame_bytes: Optional[int] = None,
    ):
        if not url.startswith(("ws://", "wss://")):
            raise ValueError(f"policy url must be ws:// or wss://, got {url!r}")
        self.url = url
        self.inference_timeout = float(inference_timeout)
        self.connect_timeout = float(connect_timeout)
        # The first connection may wait for a model to load (connect_retries);
        # once a server has answered, a missing server is a failure, not a
        # slow start, so later sessions give up after reconnect_retries.
        self.connect_retries = int(connect_retries)
        self.reconnect_retries = int(reconnect_retries)
        self.retry_interval = float(retry_interval)
        self._connected_once = False
        self.max_frame_bytes = max_frame_bytes
        self.session_id: Optional[str] = None
        self.wire_config: Optional[WireConfig] = None
        self._ws = None
        self._step = 0

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def connect(self, instruction: str = "") -> WireConfig:
        """Open a new session (resetting the policy) and return its WireConfig."""
        self.close()
        last_exc: Optional[BaseException] = None
        retries = self.reconnect_retries if self._connected_once else self.connect_retries
        for attempt in range(1, max(retries, 1) + 1):
            try:
                wire_config = self._connect_once(instruction or "")
                self._connected_once = True
                return wire_config
            except PolicyError as exc:
                if not getattr(exc, "retryable", False):
                    raise
                last_exc = exc
            except (OSError, TimeoutError) as exc:
                last_exc = exc
            except Exception as exc:  # websockets handshake / closed errors
                if type(exc).__module__.startswith("websockets"):
                    last_exc = exc
                else:
                    raise
            self.close()
            logger.warning(
                "Policy connect attempt %d/%d to %s failed: %s",
                attempt, retries, self.url, last_exc,
            )
            if attempt < retries:
                time.sleep(self.retry_interval)
        raise ConnectionError(f"Cannot connect to policy at {self.url}: {last_exc}")

    def _connect_once(self, instruction: str) -> WireConfig:
        from websockets.sync.client import connect

        self._ws = connect(
            self.url,
            open_timeout=self.connect_timeout,
            max_size=self.max_frame_bytes,
            compression=None,
        )
        self.session_id = uuid.uuid4().hex
        self._step = 0
        self._ws.send(json.dumps({
            "type": "hello",
            "session_id": self.session_id,
            "payload": {"protocol_version": PROTOCOL_VERSION, "instruction": instruction},
        }))
        header = self._read_header(timeout=self.inference_timeout)
        payload = header.get("payload", {})
        if header["type"] == "error":
            exc = PolicyError(str(payload.get("message") or "policy handshake failed"))
            exc.retryable = payload.get("retryable") is True
            raise exc
        if (header["type"] != "ready"
                or header.get("session_id") != self.session_id
                or payload.get("protocol_version") != PROTOCOL_VERSION
                or not isinstance(payload.get("wire_config"), dict)):
            raise PolicyError(f"unexpected handshake reply: {header!r}")
        self.wire_config = WireConfig.from_dict(payload["wire_config"])
        return self.wire_config

    def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def __enter__(self) -> "SyncPolicyClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def infer(self, obs: Observation) -> Action:
        """Send one observation and block until its action chunk arrives."""
        if self._ws is None:
            raise ConnectionError("policy session is not connected; call connect() first")
        step = self._step
        self._step += 1
        obs.kwargs = dict(obs.kwargs or {})
        obs.kwargs["obs_step"] = step
        obs.kwargs.setdefault("obs_send_timestamp", time.time())
        body = obs.to_bytes()
        self._ws.send(json.dumps({
            "type": "infer",
            "session_id": self.session_id,
            "payload": {"obs_bytes": len(body), "step": step, "run_id": self.session_id},
        }))
        self._ws.send(body)

        header = self._read_header(timeout=self.inference_timeout)
        payload = header.get("payload", {})
        if header["type"] == "error":
            raise PolicyError(str(payload.get("message") or "policy inference failed"))
        if header["type"] != "action" or header.get("session_id") != self.session_id:
            raise PolicyError(f"unexpected inference reply: {header!r}")
        size = payload.get("action_bytes")
        frame = self._ws.recv(timeout=self.inference_timeout)
        if not isinstance(frame, bytes) or len(frame) != size:
            raise PolicyError("action binary frame does not match action_bytes")
        action = Action.from_bytes(frame)
        echoed = (action.kwargs or {}).get("obs_step")
        if echoed is not None and echoed != step:
            raise PolicyError(f"action obs_step={echoed} does not match request step={step}")
        return action

    def _read_header(self, timeout: float) -> dict:
        raw = self._ws.recv(timeout=timeout)
        if not isinstance(raw, str):
            raise PolicyError("expected a JSON text header")
        header = json.loads(raw)
        if not isinstance(header, dict) or not isinstance(header.get("type"), str):
            raise PolicyError("header must contain a string type")
        return header
