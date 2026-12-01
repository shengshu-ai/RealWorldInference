"""Single-slave WebSocket inference server using the existing RWI policy API."""

import asyncio
import contextlib
import json

import websockets
from websockets import exceptions

from policy import runtime
from utils import logging_utils, message

logger = logging_utils.setup_logger("DirectPolicyServer")
PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 64 * 1024 * 1024


class DirectPolicyServer:
    """Own one policy connection until its pending model work has finished.

    The caller owns the runtime's policy and closes it after ``serve`` returns.
    Handlers may be used with ``websockets.serve`` for loopback tests.
    """

    def __init__(
        self,
        policy_runtime: runtime.PolicyRuntime,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        handshake_timeout: float = 30.0,
        frame_timeout: float = 30.0,
    ):
        self._runtime = policy_runtime
        self.host = host
        self.port = port
        self._handshake_timeout = handshake_timeout
        self._frame_timeout = frame_timeout
        self._session_lock = asyncio.Lock()
        self._infer_lock = asyncio.Lock()

    async def serve(self) -> None:
        """Listen until cancelled; drain active model work before returning."""
        async with websockets.serve(
            self.handle_connection,
            self.host,
            self.port,
            max_size=MAX_FRAME_BYTES,
            close_timeout=5,
            ping_interval=15,
            ping_timeout=30,
        ):
            logger.info("Listening on ws://%s:%s", self.host, self.port)
            await asyncio.Future()

    async def _run_policy(self, function, *args):
        # Cancelling an asyncio future does not stop its GPU/worker thread.
        # Keep both locks until that thread finishes, including repeated cancels.
        async with self._infer_lock:
            worker = asyncio.get_running_loop().run_in_executor(
                None, function, *args,
            )
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                while not worker.done():
                    try:
                        await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                with contextlib.suppress(Exception):
                    worker.result()
                raise

    async def handle_connection(self, ws) -> None:
        """Accept hello, then serial infer header/binary pairs on one socket."""
        session_id = None
        send_lock = asyncio.Lock()
        try:
            raw = await asyncio.wait_for(
                ws.recv(), timeout=self._handshake_timeout,
            )
            hello = self._header(raw, "hello")
            session_id = hello.get("session_id")
            if not isinstance(session_id, str) or not session_id:
                raise ValueError("hello requires a non-empty session_id")
            payload = hello["payload"]
            if payload.get("protocol_version") != PROTOCOL_VERSION:
                raise ValueError("unsupported protocol_version")
            instruction = payload.get("instruction")
            if not isinstance(instruction, str):
                raise ValueError("hello requires an instruction string")
            if self._session_lock.locked():
                await self._send_error(
                    ws, send_lock, session_id, "policy already has an active slave",
                    retryable=True,
                )
                await ws.close(code=1013, reason="policy busy")
                return
            async with self._session_lock:
                wire_config = await self._run_policy(
                    self._runtime.initialize_session, session_id, instruction,
                )
                await self._send_frames(ws, send_lock, json.dumps({
                    "type": "ready", "session_id": session_id,
                    "payload": {
                        "protocol_version": PROTOCOL_VERSION,
                        "wire_config": wire_config.to_dict(),
                    },
                }))
                while True:
                    header = self._header(await ws.recv(), "infer")
                    if header.get("session_id") != session_id:
                        raise ValueError("infer session_id does not match hello")
                    payload = header["payload"]
                    size = payload.get("obs_bytes")
                    step = payload.get("step")
                    if type(size) is not int or not 0 < size <= MAX_FRAME_BYTES:
                        raise ValueError("infer requires a valid obs_bytes length")
                    if type(step) is not int or step < 0:
                        raise ValueError("infer requires a non-negative step")
                    obs_frame = await asyncio.wait_for(
                        ws.recv(), timeout=self._frame_timeout,
                    )
                    if not isinstance(obs_frame, bytes) or len(obs_frame) != size:
                        raise ValueError("observation binary frame/length mismatch")
                    action_bytes = await self._run_policy(
                        self._infer, obs_frame, step, instruction,
                    )
                    await self._send_frames(
                        ws, send_lock,
                        json.dumps({
                            "type": "action", "session_id": session_id,
                            "payload": {"action_bytes": len(action_bytes)},
                        }),
                        action_bytes,
                    )
        except exceptions.ConnectionClosed:
            logger.info("Slave disconnected session=%s", session_id)
        except asyncio.CancelledError:
            await ws.close(code=1001, reason="policy handler cancelled")
            raise
        except Exception as exc:
            # A bad frame or failed model leaves this session unusable. End it
            # explicitly so reconnect always resets policy state before ready.
            logger.warning("Session failed session=%s: %s", session_id, exc)
            with contextlib.suppress(exceptions.ConnectionClosed, TimeoutError):
                await self._send_error(
                    ws, send_lock, session_id,
                    str(exc) or "WebSocket frame timed out",
                )
                await ws.close(code=1011, reason="policy session failed")

    @staticmethod
    def _header(raw, expected: str) -> dict:
        if not isinstance(raw, str):
            raise ValueError(f"expected {expected} text header")
        header = json.loads(raw)
        if not isinstance(header, dict) or header.get("type") != expected:
            raise ValueError(f"expected {expected} message")
        if not isinstance(header.get("payload"), dict):
            raise ValueError(f"{expected} requires an object payload")
        return header

    def _infer(self, obs_frame: bytes, step: int, instruction: str) -> bytes:
        observation = message.Observation.from_bytes(obs_frame)
        observation.kwargs = dict(observation.kwargs or {})
        if observation.kwargs.get("obs_step", step) != step:
            raise ValueError("observation obs_step does not match infer step")
        observation.kwargs["obs_step"] = step
        action = self._runtime.infer(observation, instruction)
        runtime.attach_observation_metadata(action, observation)
        return action.to_bytes()

    async def _send_frames(self, ws, send_lock, *frames) -> None:
        async with send_lock:
            for frame in frames:
                await asyncio.wait_for(ws.send(frame), self._frame_timeout)

    async def _send_error(
        self, ws, send_lock, session_id, reason, *, retryable=False,
    ) -> None:
        await self._send_frames(ws, send_lock, json.dumps({
            "type": "error", "session_id": session_id,
            "payload": {"message": reason, "retryable": retryable},
        }))
