"""Direct policy WebSocket client for robot-to-policy inference."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time

from slave.communication import base


class DirectClient(base.Communication):
    """Exchange one observation/action request at a time with a policy."""

    def __init__(self, config: dict):
        server = config.get("server") or {}
        super().__init__(server.get("url", ""), server)
        self._instruction = (config.get("inference") or {}).get("instruction", "")
        self._inference_timeout = float(server.get("inference_timeout", 120.0))
        if not math.isfinite(self._inference_timeout) or self._inference_timeout <= 0:
            raise ValueError("server.inference_timeout must be positive and finite")
        self._pending_step = None
        self._timeout_task = None

    async def _handshake(self, hello: dict) -> base.Event:
        await self._send_frames(json.dumps({
            "type": "hello", "session_id": self.connection_id,
            "payload": {"protocol_version": 1, "instruction": self._instruction},
        }))
        header = await self._read_header(timeout=10.0)
        payload = header.get("payload", {})
        if header["type"] == "error":
            error = str(payload.get("message") or "Direct policy handshake failed")
            if payload.get("retryable") is True:
                raise base.ProtocolError(error)
            raise RuntimeError(error)
        if (header["type"] != "ready"
                or header.get("session_id") != self.connection_id
                or type(payload.get("protocol_version")) is not int
                or payload.get("protocol_version") != 1
                or not isinstance(payload.get("wire_config"), dict)):
            raise base.ProtocolError("Expected ready with matching session and protocol v1")
        return base.Event(
            base.EventType.CONNECTED, self.connection_id,
            {"wire_config": payload["wire_config"]},
        )

    async def _receive(self, handler: base.Handler) -> None:
        while not self._closed.is_set():
            header = await self._read_header()
            action = None
            if header["type"] == "action":
                action = await self._read_action(header)
            if header.get("session_id") != self.connection_id:
                raise base.ProtocolError("Response belongs to another connection")
            if header["type"] == "action":
                step = (action.kwargs or {}).get("obs_step")
                if (self._pending_step is None or type(step) is not int
                        or step != self._pending_step):
                    raise base.ProtocolError("Action obs_step does not match pending request")
                await self._clear_pending()
                await self._dispatch(handler, base.Event(
                    base.EventType.ACTION, self.connection_id,
                    header.get("payload", {}), action,
                ))
            elif header["type"] == "error":
                await self._clear_pending()
                await self._dispatch(handler, base.Event(
                    base.EventType.ERROR, self.connection_id,
                    header.get("payload", {}),
                ))
            else:
                raise base.ProtocolError(f"Unsupported direct message: {header['type']}")

    async def send_observation(self, obs, session_id, run_id, step) -> None:
        if not self.connected or session_id != self.connection_id:
            raise ConnectionError("Direct policy session is not connected")
        if self._pending_step is not None:
            raise RuntimeError("A direct inference request is already pending")
        if type(step) is not int or step < 0:
            raise ValueError("Observation step must be a nonnegative integer")
        obs.kwargs = dict(obs.kwargs or {})
        obs.kwargs["obs_step"] = step
        obs.kwargs.setdefault("obs_send_timestamp", time.time())
        body = obs.to_bytes()
        header = json.dumps({
            "type": "infer", "session_id": session_id,
            "payload": {"obs_bytes": len(body), "step": step, "run_id": run_id},
        })
        self._pending_step = step
        self._timeout_task = asyncio.create_task(
            self._expire_request(self._ws, self.connection_id, step)
        )
        try:
            await self._send_frames(header, body)
        except BaseException:
            await self._clear_pending()
            raise

    async def _expire_request(self, ws, connection_id, step) -> None:
        await asyncio.sleep(self._inference_timeout)
        if (self._ws is ws and self.connection_id == connection_id
                and self._pending_step == step):
            self._disconnect_reason = "Direct inference response timed out"
            self._pending_step = None
            self.connected = False
            await ws.close()

    async def _clear_pending(self) -> None:
        self._pending_step = None
        timer = self._timeout_task
        self._timeout_task = None
        if timer is not None:
            timer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await timer

    async def _cleanup_connection(self) -> None:
        await self._clear_pending()
