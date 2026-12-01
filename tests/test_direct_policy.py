"""Direct Policy WebSocket protocol contracts."""

import asyncio
import json
import threading
import unittest

import numpy as np
import websockets

from policy import direct_server, runtime
from policy.policies import base_policy
from utils import message


class RecordingPolicy(base_policy.BasePolicy):
    def __init__(self):
        self.events = []
        self.observation = None
        self.fail_infer = False
        self.fail_reset = False
        self.block = False
        self.entered = threading.Event()
        self.release = threading.Event()
        self.thread_ids = []

    def set_session_id(self, session_id):
        self.events.append(("session", session_id))

    def reset(self):
        self.thread_ids.append(threading.get_ident())
        self.events.append(("reset",))
        self.observation = None
        if self.fail_reset:
            raise RuntimeError("reset failed")

    def set_instruction(self, instruction):
        self.events.append(("instruction", instruction))

    def get_wire_config(self):
        return message.WireConfig(video_action_rate=2, video_length=-1)

    def update_obs(self, observation):
        self.observation = observation

    def get_action(self):
        self.thread_ids.append(threading.get_ident())
        self.entered.set()
        if self.block and not self.release.wait(3):
            raise RuntimeError("test worker release timed out")
        if self.fail_infer:
            raise RuntimeError("inference failed")
        return message.Action(
            np.asarray([self.observation.state], dtype=np.float32),
            policy_value="preserved",
        )


class DirectPolicyTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.policy = RecordingPolicy()
        self.implementation = direct_server.DirectPolicyServer(
            runtime.PolicyRuntime(self.policy), handshake_timeout=0.2, frame_timeout=0.2,
        )
        self.handlers = []

        async def handle(ws):
            self.handlers.append(asyncio.current_task())
            await self.implementation.handle_connection(ws)

        self.server = await websockets.serve(handle, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"

    async def asyncTearDown(self):
        self.policy.release.set()
        self.server.close()
        await self.server.wait_closed()

    async def connect(self, session_id="s1", instruction="pick up cup"):
        ws = await websockets.connect(self.url)
        self.addAsyncCleanup(ws.close)
        await ws.send(json.dumps({
            "type": "hello", "session_id": session_id,
            "payload": {"protocol_version": 1, "instruction": instruction},
        }))
        return ws, json.loads(await asyncio.wait_for(ws.recv(), 2))

    async def send_observation(self, ws, *, session_id="s1", step=4):
        obs = message.Observation(
            images={"camera": np.arange(12, dtype=np.uint8).reshape(1, 2, 2, 3)},
            state=np.array([-0.0, 1.5], dtype=np.float32),
            action_constraint=np.array([[1.0, 2.0]], dtype=np.float32),
            instruction="observation instruction",
            image_format="raw", timestamp=123.0,
            obs_step=step, capture_timestamp=122.0, obs_send_timestamp=124.0,
            rtc_metadata={"constraint_steps": 1},
        )
        frame = obs.to_bytes()
        await ws.send(json.dumps({
            "type": "infer", "session_id": session_id,
            "payload": {"obs_bytes": len(frame), "step": step, "run_id": "r1"},
        }))
        await ws.send(frame)
        return obs

    async def test_ready_action_metadata_and_reconnect_reset(self):
        ws, ready = await self.connect()
        self.assertEqual(ready["type"], "ready")
        self.assertEqual(ready["payload"]["protocol_version"], 1)
        self.assertEqual(
            ready["payload"]["wire_config"], self.policy.get_wire_config().to_dict(),
        )
        obs = await self.send_observation(ws)
        header = json.loads(await ws.recv())
        frame = await ws.recv()
        self.assertEqual(header, {
            "type": "action", "session_id": "s1",
            "payload": {"action_bytes": len(frame)},
        })
        action = message.Action.from_bytes(frame)
        self.assertEqual(action.action.tobytes(), obs.state.tobytes())
        self.assertEqual(action.timestamp, 123.0)
        self.assertEqual(action.kwargs, {
            "policy_value": "preserved", "obs_step": 4,
            "obs_send_timestamp": 124.0, "capture_timestamp": 122.0,
        })
        self.assertEqual(self.policy.observation.instruction, "pick up cup")
        self.assertEqual(
            self.policy.observation.action_constraint.tobytes(),
            obs.action_constraint.tobytes(),
        )
        self.assertEqual(self.policy.observation.kwargs["rtc_metadata"], {"constraint_steps": 1})
        self.assertTrue(all(i != threading.get_ident() for i in self.policy.thread_ids))
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(ws.recv(), 0.02)
        await ws.close()
        await asyncio.wait_for(self.handlers[0], 2)
        _, ready = await self.connect("s2", "new task")
        self.assertEqual(ready["session_id"], "s2")
        self.assertEqual(self.policy.events, [
            ("session", "s1"), ("reset",), ("instruction", "pick up cup"),
            ("session", "s2"), ("reset",), ("instruction", "new task"),
        ])
        self.assertIsNone(self.policy.observation)

    async def test_busy_until_disconnected_inference_finishes(self):
        ws, _ = await self.connect()
        self.policy.block = True
        await self.send_observation(ws)
        self.assertTrue(await asyncio.to_thread(self.policy.entered.wait, 2))
        await ws.close()
        _, reply = await self.connect("s2")
        self.assertEqual(reply["type"], "error")
        self.assertIn("active slave", reply["payload"]["message"])
        self.assertTrue(reply["payload"]["retryable"])
        self.assertEqual(len(self.policy.events), 3)
        self.policy.release.set()
        await asyncio.wait_for(self.handlers[0], 2)
        _, ready = await self.connect("s3")
        self.assertEqual(ready["type"], "ready")
        self.assertEqual(self.policy.events[-3], ("session", "s3"))

    async def test_cancelled_handler_keeps_slot_until_worker_finishes(self):
        ws, _ = await self.connect()
        self.policy.block = True
        await self.send_observation(ws)
        self.assertTrue(await asyncio.to_thread(self.policy.entered.wait, 2))
        handler = self.handlers[0]
        handler.cancel()
        _, reply = await self.connect("s2")
        self.assertEqual(reply["type"], "error")
        self.assertFalse(handler.done())
        handler.cancel()  # Repeated cancellation must not release the GPU lock.
        await asyncio.sleep(0)
        self.assertFalse(handler.done())
        self.policy.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(handler, 2)
        _, ready = await self.connect("s3")
        self.assertEqual(ready["type"], "ready")

    async def test_handshake_timeout_and_invalid_protocol(self):
        ws = await websockets.connect(self.url)
        self.addAsyncCleanup(ws.close)
        reply = json.loads(await asyncio.wait_for(ws.recv(), 2))
        self.assertEqual(reply["type"], "error")
        await ws.wait_closed()
        ws = await websockets.connect(self.url)
        self.addAsyncCleanup(ws.close)
        await ws.send(json.dumps({
            "type": "hello", "session_id": "s1",
            "payload": {"protocol_version": 2, "instruction": "task"},
        }))
        reply = json.loads(await ws.recv())
        self.assertIn("protocol_version", reply["payload"]["message"])
        self.assertEqual(self.policy.events, [])

    async def test_bad_observation_frames_fail_before_inference(self):
        for frame in ("not binary", b"bad pickle"):
            with self.subTest(frame=frame):
                ws, _ = await self.connect()
                await ws.send(json.dumps({
                    "type": "infer", "session_id": "s1",
                    "payload": {"obs_bytes": len(frame), "step": 0, "run_id": "r"},
                }))
                await ws.send(frame)
                self.assertEqual(json.loads(await ws.recv())["type"], "error")
                await ws.wait_closed()
                await asyncio.wait_for(self.handlers[-1], 2)
        self.assertFalse(self.policy.entered.is_set())

    async def test_missing_binary_and_wrong_session_are_rejected(self):
        ws, _ = await self.connect()
        await ws.send(json.dumps({
            "type": "infer", "session_id": "s1",
            "payload": {"obs_bytes": 10, "step": 0, "run_id": "r"},
        }))
        self.assertEqual(json.loads(await ws.recv())["type"], "error")
        await ws.wait_closed()
        await asyncio.wait_for(self.handlers[-1], 2)
        ws, _ = await self.connect()
        await self.send_observation(ws, session_id="old")
        reply = json.loads(await ws.recv())
        self.assertIn("session_id", reply["payload"]["message"])
        self.assertFalse(self.policy.entered.is_set())

    async def test_model_failures_are_errors_and_allow_clean_reconnect(self):
        self.policy.fail_reset = True
        ws, reply = await self.connect()
        self.assertEqual(reply["type"], "error")
        self.assertIn("reset failed", reply["payload"]["message"])
        self.assertFalse(reply["payload"]["retryable"])
        await ws.wait_closed()
        await asyncio.wait_for(self.handlers[-1], 2)
        self.policy.fail_reset = False
        self.policy.fail_infer = True
        ws, _ = await self.connect("s2")
        await self.send_observation(ws, session_id="s2")
        reply = json.loads(await ws.recv())
        self.assertEqual(reply["type"], "error")
        self.assertIn("inference failed", reply["payload"]["message"])
