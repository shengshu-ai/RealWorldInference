"""Sequence observations and apply matching direct policy replies."""

from __future__ import annotations

import asyncio
import contextlib
import time

import numpy as np

from slave.executors import diagnostics
from utils.logging_utils import setup_logger
from utils.message import Action

logger = setup_logger("SlaveAgent")


class InferenceSession:
    def __init__(self, executor, communication, *, on_error, thread_pool):
        self._executor = executor
        self._communication = communication
        self._on_error = on_error
        self._thread_pool = thread_pool
        self._task = None
        self.session_id = None
        self.run_id = ""
        self.next_step = 0
        self._last_observation = (None, None, None)

    @property
    def active(self) -> bool:
        return self.session_id is not None

    def begin(self, session_id: str, run_id: str) -> None:
        if self.active:
            raise RuntimeError("Stop the current inference session before starting another")
        self.session_id = session_id
        self.run_id = run_id
        self.next_step = 0
        self._last_observation = (None, None, None)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="inference-session")
        self._task.add_done_callback(self._log_task_failure)

    @staticmethod
    def _log_task_failure(task: asyncio.Task) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("Inference task failed", exc_info=error)

    def reconnect(self, session_id: str) -> None:
        """Retain control and the request sequence after reconnecting."""
        self.session_id = session_id

    def on_disconnected(self) -> None:
        self._executor.on_policy_disconnected()

    async def receive(self, action: Action) -> None:
        """Validate a reply, report timing, and offer it to the executor."""
        try:
            if "rl" in (action.kwargs or {}):
                raise ValueError("Unexpected RL action metadata")
            action = self._executor.prepare_action(action)
            diagnostics.log_action_timing(action, max_action_age_warning_s=5.0)
            self._executor.log_action_vs_observation(action, *self._last_observation)
            await asyncio.get_running_loop().run_in_executor(
                self._thread_pool, self._executor.execute_prepared, action,
            )
        except Exception as error:
            await self._on_error(error)
            raise

    async def stop(self) -> None:
        """Stop publishing before cancelling the task that produces observations."""
        task = self._task
        self._task = None
        self.session_id = None
        try:
            self._executor.stop()
        finally:
            if task is not None and task is not asyncio.current_task():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def _run(self) -> None:
        try:
            await self._send_observations()
        except Exception as error:
            if self.active:
                await self._on_error(error)

    async def _send_observations(self) -> None:
        loop = asyncio.get_running_loop()
        while self.active:
            if not self._communication.connected:
                await asyncio.sleep(0.05)
                continue
            await loop.run_in_executor(None, self._executor.wait_ready_for_inference)
            request_sent = False
            try:
                if not self.active or not self._communication.connected:
                    continue
                obs = self._executor.get_observation()
                if obs is None:
                    await asyncio.sleep(0.01)
                    continue
                obs = self._executor.prepare_obs(obs)
                step = self.next_step
                state = None if obs.state is None else np.asarray(obs.state, dtype=np.float64).copy()
                self._last_observation = (state, obs.timestamp, step)
                obs.kwargs = dict(obs.kwargs or {})
                obs.kwargs["obs_send_timestamp"] = time.time()
                obs.kwargs["obs_step"] = step
                self._executor.on_inference_started()
                try:
                    await self._communication.send_observation(
                        obs, self.session_id, self.run_id, step,
                    )
                except ConnectionError:
                    await asyncio.sleep(0.05)
                    continue
                request_sent = True
                self.next_step += 1
            finally:
                if not request_sent:
                    self._executor.discard_inference_result()
        logger.info("Inference loop ended after %s steps", self.next_step)
