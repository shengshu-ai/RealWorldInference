"""Run the slave, executor and policy over WebSocket with a fake robot."""

import asyncio
import contextlib
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import websockets

from controllers.base import BaseRobot
from policy.direct_server import DirectPolicyServer
from policy.runtime import PolicyRuntime
from slave.agent import SlaveAgent
from slave.communication.base import HandlerError
from tests.test_direct_policy import RecordingPolicy
from utils.message import Observation


async def until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), 5)


class Robot(BaseRobot):
    action_contract_dim = 2

    def __init__(self):
        super().__init__({"action_type": "qpos"})
        self.started = 0
        self.stopped = 0
        self.commands = []

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def get_observation(self, *, require_cameras=True):
        return Observation(
            images={}, state=np.array([0.2, -0.3]), timestamp=time.time(),
        )

    def publish_action(self, action):
        self.commands.append(action)


class DirectAgentTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.policy = RecordingPolicy()
        self.sockets = []
        implementation = DirectPolicyServer(PolicyRuntime(self.policy))

        async def handle(ws):
            self.sockets.append(ws)
            await implementation.handle_connection(ws)

        self.server = await websockets.serve(handle, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.robot = Robot()
        settings = {
            "client_id": "loopback-robot",
            "server": {"backend": "direct", "url": f"ws://127.0.0.1:{port}"},
            "inference": {"instruction": "右臂抓盘子"},
            "observation": {"publish_rate": 5},
            "action": {
                "publish_rate": 50, "chunk_rate": 3, "async_mode": "sync",
                "async_min_remaining": 20, "blend": {"enabled": False},
                "interpolation": {"enabled": True, "class": "TimeBasedInterpolation"},
            },
            "controller": {
                "type": "fake",
                "action_type": "qpos",
                "layout": {
                    "dim": 2, "quat_segments": [], "no_filter_indices": [],
                    "xyz_segments": [], "jump_threshold": 999.0,
                },
            },
            "filter": {"enabled": False},
        }
        with patch("slave.agent.get_controller", return_value=self.robot):
            self.agent = SlaveAgent(settings)
        self.agent.executor.execute_prepared = Mock(
            wraps=self.agent.executor.execute_prepared,
        )
        self.task = None

    async def asyncTearDown(self):
        self.policy.release.set()
        await self.agent.shutdown("test cleanup")
        if self.task is not None:
            with contextlib.suppress(asyncio.CancelledError, HandlerError):
                await asyncio.wait_for(self.task, 3)
        self.server.close()
        await self.server.wait_closed()

    async def test_ready_starts_inference_and_executes_correlated_action(self):
        original = self.policy.get_action

        def moving_action():
            action = original()
            action.action += 0.1
            return action

        self.policy.get_action = moving_action
        self.task = asyncio.create_task(self.agent.run())
        await until(lambda: any(
            np.allclose(command.action, [0.3, -0.2])
            for command in self.robot.commands
        ))
        self.assertEqual(self.robot.started, 1)
        self.assertEqual(self.policy.observation.instruction, "右臂抓盘子")
        action = self.agent.executor.execute_prepared.call_args.args[0]
        self.assertEqual(action.action.shape, (1, 2))
        self.assertIn("obs_step", action.kwargs)
        await self.agent.shutdown("local stop")
        self.assertEqual(self.robot.stopped, 1)
        self.assertFalse(self.agent._communication.connected)

    async def test_reconnect_discards_pending_action_without_restarting_robot(self):
        self.policy.block = True
        self.task = asyncio.create_task(self.agent.run())
        self.assertTrue(await asyncio.to_thread(self.policy.entered.wait, 3))
        first_session = self.agent._inference.session_id
        first_step = self.agent._inference.next_step
        await self.sockets[0].close()
        await until(lambda: not self.agent._communication.connected)
        await until(lambda: not self.agent.executor._inference_in_flight)
        self.agent.executor.execute_prepared.assert_not_called()
        self.policy.block = False
        self.policy.release.set()
        await until(lambda: self.agent.executor.execute_prepared.called)
        self.assertNotEqual(self.agent._inference.session_id, first_session)
        self.assertGreater(self.agent._inference.next_step, first_step)
        self.assertEqual(self.robot.started, 1)
        self.assertEqual(sum(event[0] == "reset" for event in self.policy.events), 2)

    async def test_wrong_action_dimension_ends_run_before_execution(self):
        original = self.policy.get_action

        def wrong_dimension():
            action = original()
            action.action = np.zeros((1, 3))
            return action

        self.policy.get_action = wrong_dimension
        self.task = asyncio.create_task(self.agent.run())
        with self.assertRaises(HandlerError):
            await asyncio.wait_for(self.task, 3)
        self.agent.executor.execute_prepared.assert_not_called()
        for command in self.robot.commands:
            np.testing.assert_allclose(command.action, [0.2, -0.3])
        self.assertFalse(self.agent._communication.connected)
