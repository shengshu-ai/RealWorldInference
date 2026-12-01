"""Shared WebSocket lifecycle and complete-message transport boundary."""

from __future__ import annotations

import abc
import asyncio
import contextlib
import json
import logging
import ssl
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

import websockets
from websockets import exceptions

from utils import message

logger = logging.getLogger("Communication")


class EventType(str, Enum):
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    ACTION = "action"
    ERROR = "error"


@dataclass
class Event:
    """A decoded transport event, without robot execution side effects."""

    type: EventType
    session_id: str | None = None
    payload: dict = field(default_factory=dict)
    action: message.Action | None = None


Handler = Callable[[Event], Awaitable[None]]


class ProtocolError(ValueError):
    """A peer violated the framing or handshake contract."""


class HandlerError(RuntimeError):
    """The application callback failed; reconnecting cannot repair it."""


class Communication(abc.ABC):
    """Own one WebSocket reader and serialize complete outgoing messages."""

    def __init__(self, url: str, server: dict):
        if not url or not url.startswith(("ws://", "wss://")):
            raise ValueError("server.url must be a ws:// or wss:// URL")
        self.url = url
        self.connected = False
        self.connection_id: str | None = None
        self._ws: Any = None
        self._send_lock = asyncio.Lock()
        self._closed = asyncio.Event()
        self._disconnect_reason = ""
        self._ssl_context = None
        if url.startswith("wss://"):
            self._ssl_context = ssl.create_default_context()
            if server.get("insecure", False):
                self._ssl_context.check_hostname = False
                self._ssl_context.verify_mode = ssl.CERT_NONE
                logger.warning("TLS certificate verification is disabled")

    async def run(self, handler: Handler, hello: dict) -> None:
        """Connect and dispatch complete events, reconnecting until closed."""
        backoff = 1.0
        while not self._closed.is_set():
            opened = False
            try:
                async with websockets.connect(
                    self.url, max_size=50 * 1024 * 1024,
                    open_timeout=10, ping_interval=20, ping_timeout=20,
                    ssl=self._ssl_context,
                ) as ws:
                    self._ws = ws
                    opened = True
                    self.connection_id = uuid.uuid4().hex
                    self._disconnect_reason = ""
                    event = await self._handshake(hello)
                    if self._closed.is_set():
                        break
                    self.connected = True
                    backoff = 1.0
                    await self._dispatch(handler, event)
                    await self._receive(handler)
            except asyncio.CancelledError:
                raise
            except (OSError, asyncio.TimeoutError, exceptions.ConnectionClosed,
                    exceptions.InvalidHandshake, ProtocolError) as exc:
                self._disconnect_reason = self._disconnect_reason or str(exc)
                logger.warning("WebSocket connection ended: %s", exc)
            finally:
                self.connected = False
                self._ws = None
                await self._cleanup_connection()
                if opened:
                    await self._dispatch(handler, Event(
                        EventType.DISCONNECTED,
                        session_id=self.connection_id,
                        payload={"reason": self._disconnect_reason or "closed"},
                    ))
            if not self._closed.is_set():
                try:
                    await asyncio.wait_for(self._closed.wait(), backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 30.0)

    async def _dispatch(self, handler: Handler, event: Event) -> None:
        try:
            await handler(event)
        except Exception as exc:
            raise HandlerError(f"Application handler failed for {event.type}") from exc

    async def close(self) -> None:
        """Close the socket and immediately interrupt reconnect backoff."""
        self._closed.set()
        self.connected = False
        ws = self._ws
        if ws is not None:
            await ws.close()

    async def _send_frames(self, header: str, body: bytes | None = None) -> None:
        ws = self._ws
        async with self._send_lock:
            if ws is None or ws is not self._ws or self._closed.is_set():
                raise ConnectionError("WebSocket is not connected")
            try:
                await ws.send(header)
                if body is not None:
                    await ws.send(body)
            except (OSError, exceptions.ConnectionClosed) as exc:
                self.connected = False
                with contextlib.suppress(Exception):
                    await ws.close()
                raise ConnectionError("WebSocket send failed") from exc
            except BaseException:
                # A cancelled or partial pair cannot be resumed on this stream.
                self.connected = False
                with contextlib.suppress(Exception):
                    await ws.close()
                raise

    async def _read_header(self, timeout: float | None = None) -> dict:
        raw = await asyncio.wait_for(self._ws.recv(), timeout)
        if not isinstance(raw, str):
            raise ProtocolError("Expected a JSON text header")
        try:
            header = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ProtocolError("Invalid JSON header") from exc
        if not isinstance(header, dict) or not isinstance(header.get("type"), str):
            raise ProtocolError("Header must contain a string type")
        if not isinstance(header.get("payload", {}), dict):
            raise ProtocolError("Header payload must be an object")
        return header

    async def _read_action(self, header: dict) -> message.Action:
        size = header.get("payload", {}).get("action_bytes")
        if type(size) is not int or size <= 0:
            raise ProtocolError("action_bytes must be a positive integer")
        body = await asyncio.wait_for(self._ws.recv(), 10.0)
        if not isinstance(body, bytes) or len(body) != size:
            raise ProtocolError("Action binary frame does not match action_bytes")
        try:
            return message.Action.from_bytes(body)
        except Exception as exc:
            raise ProtocolError("Cannot decode action binary frame") from exc

    @abc.abstractmethod
    async def _handshake(self, hello: dict) -> Event:
        """Register the connection and return its connected event."""

    @abc.abstractmethod
    async def _receive(self, handler: Handler) -> None:
        """Read complete messages in a single coroutine."""

    async def _cleanup_connection(self) -> None:
        """Release per-connection background tasks."""

    @abc.abstractmethod
    async def send_observation(self, obs, session_id, run_id, step) -> None:
        """Serialize and send an observation, raising on unsuccessful send."""
