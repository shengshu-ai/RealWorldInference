"""Start robot control only after the direct policy handshake succeeds."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import uuid

from controllers.registry import get_controller
from slave.communication.base import Event, EventType
from slave.communication.direct import DirectClient
from slave.executors.async_executor import AsyncExecutor
from slave.inference_session import InferenceSession
from utils.logging_utils import setup_logger
from utils.message import WireConfig

logger = setup_logger("SlaveAgent")


class SlaveAgent:
    def __init__(self, config: dict):
        server = config.get("server") or {}
        if server.get("backend", "direct") != "direct":
            raise ValueError("The robot slave requires the direct transport")
        instruction = (config.get("inference") or {}).get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A non-empty inference.instruction is required")

        self._communication = DirectClient(config)
        robot_cfg = config["controller"]
        robot_type = robot_cfg["type"]
        # None means use the hardware YAML value.
        robot_overrides = {key: value for key, value in robot_cfg.items()
                           if key != "type" and value is not None}
        robot = get_controller(robot_type, debug_sim=config.get("debug_sim", False),
                               **robot_overrides)
        wire = WireConfig.from_observation_config(config.get("observation", {}))
        self.executor = AsyncExecutor(config, robot, wire_config=wire)
        self._thread_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rwi")
        self._inference = InferenceSession(
            self.executor, self._communication, on_error=self._on_inference_error,
            thread_pool=self._thread_pool,
        )
        self._closing = False
        self._runtime_error = None
        self._stop_lock = asyncio.Lock()
        self._reinstall_signals = lambda: None
        logger.info("Robot=%s action=%s/%s mode=%s wire=%s", robot_type,
                    self.executor.action_type, self.executor.action_dim,
                    self.executor.mode, wire.to_dict())

    def set_process_hooks(self, reinstall_signals) -> None:
        self._reinstall_signals = reinstall_signals

    async def run(self) -> None:
        await self._communication.run(self._handle_event, {})
        if self._runtime_error is not None:
            raise self._runtime_error

    async def _start_run(self, session_id: str) -> None:
        run_id = uuid.uuid4().hex
        async with self._stop_lock:
            if self._closing:
                return
            self._inference.begin(session_id, run_id)
        try:
            self.executor.reset()
            # ROS can replace process handlers while initializing its SDK.
            self.executor.start_controller()
            self._reinstall_signals()
            obs = await asyncio.get_running_loop().run_in_executor(
                self._thread_pool, self.executor.get_observation,
            )
            if self._closing:
                return
            if obs is not None and obs.state is not None:
                self.executor.seed_hold_state(obs.state)
            self.executor.start()
            self._inference.start()
            logger.info("Run started: session=%s run_id=%s", session_id, run_id)
        except Exception:
            await self.stop_run("Startup failed")
            raise

    async def _handle_event(self, event: Event) -> None:
        if self._closing:
            return
        if event.type == EventType.CONNECTED:
            self.executor.apply_wire_config(WireConfig.from_dict(event.payload["wire_config"]))
            if self._inference.active:
                self._inference.reconnect(event.session_id)
            else:
                await self._start_run(event.session_id)
        elif event.type == EventType.DISCONNECTED:
            self._inference.on_disconnected()
        elif event.type == EventType.ACTION:
            if event.session_id != self._inference.session_id:
                return
            if event.action is None:
                raise ValueError("Action event has no decoded action")
            await self._inference.receive(event.action)
        elif event.type == EventType.ERROR:
            error = RuntimeError(event.payload.get("message") or "Policy error")
            await self._on_inference_error(error)
            raise error

    async def stop_run(self, reason: str) -> None:
        async with self._stop_lock:
            if self._inference.active:
                logger.info("Stopping local session: %s", reason)
                await self._inference.stop()

    async def _on_inference_error(self, error: Exception) -> None:
        logger.error("Inference failed: %s", error, exc_info=error)
        self._runtime_error = error
        try:
            await self.stop_run("Inference failed")
        finally:
            await self._communication.close()

    async def shutdown(self, reason: str = "shutdown") -> None:
        if self._closing:
            return
        self._closing = True
        logger.info("Shutdown begin: %s", reason)
        try:
            await self.stop_run(reason)
        finally:
            try:
                self.executor.stop_controller()
            finally:
                try:
                    await self._communication.close()
                finally:
                    self._thread_pool.shutdown(wait=False, cancel_futures=True)
        logger.info("Shutdown done")


if __name__ == "__main__":
    from slave.cli import main

    main()
