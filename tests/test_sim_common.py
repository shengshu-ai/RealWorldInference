"""Simulator worker, executor, queue and result-merging contracts."""

import asyncio
import json
import os
import tempfile
import threading
import unittest
import functools
import socket
import time
from unittest.mock import patch

import numpy as np
import websockets

from controllers import registry, simulation
from controllers.simulation.common import executor as executor_module
from controllers.simulation.common import results, task_queue, worker
from controllers.simulation.common.executor import ActionContractError, SimExecutor
from controllers.simulation.common.policy_client import SyncPolicyClient
from controllers.simulation.controller import SimulationRobot, SimulatorEnvironmentError
from policy import direct_server, runtime
from policy.policies import base_policy
from utils import message


class FakeSim(SimulationRobot):
    """Counts to a horizon; succeeds when the summed action reaches a target."""

    action_dim = 2

    def __init__(self, config=None, in_collect=False):
        super().__init__(config or {"action_type": "qpos"}, in_collect)
        self.horizon = int(self.config.get("horizon", 7))
        self.target = float(self.config.get("target", 1e9))
        self.task = None
        self.episode = -1
        self.steps = 0
        self.total = 0.0
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def set_task(self, task_name):
        self.task = task_name
        self.episode = -1

    def reset(self):
        self.episode += 1
        self.steps = 0
        self.total = 0.0

    def get_observation(self, *, require_cameras=True):
        image = np.full((4, 4, 3), self.steps, dtype=np.uint8)
        return message.Observation(
            images={"cam_high": image},
            state=np.array([self.steps, self.total], dtype=np.float32),
            instruction=f"do {self.task}",
        )

    def publish_action(self, action):
        self.steps += 1
        self.total += float(np.sum(action.action))

    def is_episode_done(self):
        return self.total >= self.target or self.steps >= self.horizon

    def get_episode_result(self):
        return {"task": self.task, "episode": self.episode,
                "success": self.total >= self.target, "steps": self.steps}


class ChunkPolicy(base_policy.BasePolicy):
    def __init__(self, chunk=3, wire=None):
        self.chunk = chunk
        self.wire = wire or message.WireConfig(image_format="raw")
        self.instructions = []
        self.observations = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def set_instruction(self, instruction):
        self.instructions.append(instruction)

    def get_wire_config(self):
        return self.wire

    def update_obs(self, observation):
        self.observations.append(observation)

    def get_action(self):
        return message.Action(np.ones((self.chunk, 2), dtype=np.float32))


class PolicyServerThread:
    def __init__(self, policy):
        self.policy = policy
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        asyncio.set_event_loop(self.loop)
        impl = direct_server.DirectPolicyServer(runtime.PolicyRuntime(self.policy))

        async def start():
            self.server = await websockets.serve(impl.handle_connection, "127.0.0.1", 0)
            self.url = f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
            self.ready.set()

        self.loop.run_until_complete(start())
        self.loop.run_forever()

    def __enter__(self):
        self.thread.start()
        self.ready.wait(5)
        return self

    def __exit__(self, *exc):
        async def shutdown():
            self.server.close()
            await self.server.wait_closed()

        asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


class ExecutorTest(unittest.TestCase):
    def test_stops_inside_chunk_when_episode_done(self):
        sim = FakeSim({"action_type": "qpos", "horizon": 100, "target": 4})
        sim.reset()
        executor = SimExecutor(sim, action_dim=2)
        executed = executor.execute(message.Action(np.ones((10, 2))))
        self.assertEqual(executed, 2)
        self.assertTrue(sim.is_episode_done())

    def test_rejects_wrong_dim_and_nonfinite(self):
        sim = FakeSim()
        executor = SimExecutor(sim, action_dim=2)
        with self.assertRaises(ValueError):
            executor.execute(message.Action(np.ones((2, 3))))
        with self.assertRaises(ValueError):
            executor.execute(message.Action(np.array([[np.nan, 0.0]])))

    def test_video_buffer_follows_wire_config(self):
        sim = FakeSim({"action_type": "qpos", "horizon": 100})
        sim.reset()
        executor = SimExecutor(sim, action_dim=2)
        executor.apply_wire_config(message.WireConfig(video_length=-1, video_action_rate=2))
        first = executor.prepare_obs(sim.get_observation())
        self.assertEqual(first.images["cam_high"].shape[0], 1)
        executor.execute(message.Action(np.zeros((4, 2))))
        second = executor.prepare_obs(sim.get_observation())
        self.assertEqual(second.images["cam_high"].shape[0], 2)


class FrameLagWarningTest(unittest.TestCase):
    """Uneven chunks keep evenly spaced history; the executor only warns."""

    def make(self, video_length=3, rate=3, **sim_config):
        sim = FakeSim({"action_type": "qpos", "horizon": 100, **sim_config})
        sim.reset()
        executor = SimExecutor(sim, action_dim=2)
        executor.apply_wire_config(message.WireConfig(
            image_format="raw", video_length=video_length, video_action_rate=rate))
        executor.prepare_obs(sim.get_observation())
        return sim, executor

    def test_uneven_chunk_warns_once_with_lag(self):
        sim, executor = self.make()
        with self.assertLogs(executor_module.logger, "WARNING") as logs:
            executor.execute(message.Action(np.zeros((5, 2))))
        self.assertEqual(len(logs.records), 1)
        text = logs.records[0].getMessage()
        self.assertIn("chunk length 5 is not a multiple of video_action_rate 3", text)
        self.assertIn("2 step(s) older than the state", text)
        sent = executor.prepare_obs(sim.get_observation())
        self.assertEqual(executor.frame_lag_steps, 2)
        # Frames stay evenly spaced: steps 0 and 3, not the current step 5.
        self.assertEqual(sent.images["cam_high"][:, 0, 0, 0].tolist(), [0, 3])
        with self.assertNoLogs(executor_module.logger, "WARNING"):
            executor.execute(message.Action(np.zeros((5, 2))))
        executor.prepare_obs(sim.get_observation())
        self.assertEqual(executor.frame_lag_steps, 1)

    def test_multiple_of_rate_does_not_warn(self):
        sim, executor = self.make()
        with self.assertNoLogs(executor_module.logger, "WARNING"):
            executor.execute(message.Action(np.zeros((6, 2))))
        executor.prepare_obs(sim.get_observation())
        self.assertEqual(executor.frame_lag_steps, 0)

    def test_single_frame_does_not_warn(self):
        sim, executor = self.make(video_length=1)
        with self.assertNoLogs(executor_module.logger, "WARNING"):
            executor.execute(message.Action(np.zeros((5, 2))))
        executor.prepare_obs(sim.get_observation())
        self.assertEqual(executor.frame_lag_steps, 0)

    def test_episode_end_mid_chunk_does_not_warn(self):
        sim, executor = self.make(horizon=4)
        with self.assertNoLogs(executor_module.logger, "WARNING"):
            self.assertEqual(executor.execute(message.Action(np.zeros((6, 2)))), 4)
        self.assertTrue(sim.is_episode_done())


class QueueAndResultsTest(unittest.TestCase):
    def test_queue_pops_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "queue.txt")
            self.assertEqual(task_queue.write_queue(path, ["a", " ", "b"]), 2)
            self.assertEqual(task_queue.pop_task(path), "a")
            self.assertEqual(task_queue.pop_task(path), "b")
            self.assertEqual(task_queue.pop_task(path), "")

    def test_merge_flags_missing_and_short_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.json")
            results.write_json_atomic(a, {"tasks": {
                "t1": {"success_rate": 1.0, "successes": 2, "total": 2},
                "t2": {"success_rate": 0.0, "successes": 0, "total": 1},
            }})
            merged = results.merge_results([a], ["t1", "t2", "t3"], 2)
            self.assertFalse(merged["complete"])
            self.assertEqual(merged["missing_tasks"], ["t3"])
            self.assertEqual(merged["wrong_episode_count"], ["t2"])
            self.assertAlmostEqual(merged["avg_success_rate"], 0.5)
            ok = results.merge_results([a], ["t1", "t2"], None)
            self.assertTrue(ok["complete"])

    def test_merge_marks_errored_episodes_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.json")
            results.write_json_atomic(a, {"tasks": {
                "t1": {"success_rate": 0.0, "successes": 0, "total": 2, "errors": 2},
            }})
            merged = results.merge_results([a], ["t1"], 2)
            self.assertFalse(merged["complete"])
            self.assertEqual(merged["errored_episodes"], 2)
            self.assertEqual(merged["errored_tasks"], {"t1": 2})


class RegistryTest(unittest.TestCase):
    def test_unknown_controller_rejected(self):
        with self.assertRaises(ValueError):
            registry.get_controller("no_such_robot")

    def test_common_is_not_a_simulator(self):
        self.assertNotIn("common", simulation.available())


class WorkerEndToEndTest(unittest.TestCase):
    def test_worker_runs_episodes_over_websocket(self):
        policy = ChunkPolicy(chunk=3)
        with PolicyServerThread(policy) as server, tempfile.TemporaryDirectory() as tmp:
            queue = os.path.join(tmp, "queue.txt")
            task_queue.write_queue(queue, ["easy", "hard"])
            out = os.path.join(tmp, "worker0")

            sim = FakeSim({"action_type": "qpos", "horizon": 7})
            original_set_task = sim.set_task

            def set_task(name):
                original_set_task(name)
                sim.target = 4 if name == "easy" else 1e9

            sim.set_task = set_task
            with patch.object(simulation, "get_controller", return_value=sim):
                tasks = worker.run_worker(
                    "fake", server.url, queue, out, num_episodes=2,
                )

            self.assertTrue(sim.started and sim.stopped)
            self.assertEqual(tasks["easy"]["successes"], 2)
            self.assertEqual(tasks["hard"]["successes"], 0)
            # Horizon 7 with chunks of 3 -> 3 requests and exactly 7 steps.
            self.assertEqual(tasks["hard"]["episodes"][0]["steps"], 7)
            self.assertEqual(tasks["hard"]["episodes"][0]["chunks"], 3)
            self.assertEqual(tasks["easy"]["episodes"][0]["steps"], 2)
            # One policy session (reset) per episode, with the sim instruction.
            self.assertEqual(policy.resets, 4)
            self.assertEqual(policy.instructions[0], "do easy")
            with open(os.path.join(out, "results.json")) as f:
                saved = json.load(f)
            self.assertEqual(saved["num_tasks"], 2)
            self.assertAlmostEqual(saved["avg_success_rate"], 0.5)

    def test_client_reports_policy_errors(self):
        class Failing(ChunkPolicy):
            def get_action(self):
                raise RuntimeError("boom")

        with PolicyServerThread(Failing()) as server:
            client = SyncPolicyClient(server.url, connect_retries=1)
            client.connect("x")
            sim = FakeSim()
            with self.assertRaises(RuntimeError):
                client.infer(sim.get_observation())
            client.close()


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class WorkerStopsEarlyTest(unittest.TestCase):
    """The worker must not grind through a queue that cannot succeed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.queue = os.path.join(self.tmp.name, "queue.txt")
        self.out = os.path.join(self.tmp.name, "worker0")
        # Fast retries so a dead server is detected in well under a second.
        fast_client = functools.partial(
            SyncPolicyClient, connect_retries=3, reconnect_retries=2, retry_interval=0.01,
        )
        patcher = patch.object(worker, "SyncPolicyClient", fast_client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_worker(self, sim, url, tasks, **kwargs):
        task_queue.write_queue(self.queue, tasks)
        with patch.object(simulation, "get_controller", return_value=sim):
            return worker.run_worker("fake", url, self.queue, self.out, **kwargs)

    def saved(self):
        with open(os.path.join(self.out, "results.json")) as f:
            return json.load(f)

    def remaining(self):
        with open(self.queue) as f:
            return [line.strip() for line in f if line.strip()]

    def test_wrong_action_dim_stops_after_first_episode(self):
        sim = FakeSim({"action_type": "qpos", "horizon": 7})
        sim.action_dim = 3  # the policy below returns 2-D actions
        with PolicyServerThread(ChunkPolicy()) as server:
            with self.assertRaises(worker.WorkerAborted):
                self.run_worker(sim, server.url, ["a", "b", "c"], num_episodes=5)
        saved = self.saved()
        self.assertIn("ActionContractError", saved["aborted"])
        self.assertEqual(saved["tasks"]["a"]["total"], 1)
        self.assertEqual(self.remaining(), ["b", "c"])  # left for other workers
        self.assertTrue(sim.stopped)

    def test_dead_policy_server_stops_quickly(self):
        sim = FakeSim({"action_type": "qpos", "horizon": 7})
        server = PolicyServerThread(ChunkPolicy()).__enter__()
        original_reset = sim.reset

        def reset_then_kill_server():
            original_reset()
            if sim.task == "a" and sim.episode == 1:
                server.__exit__(None, None, None)  # the server dies after one episode

        sim.reset = reset_then_kill_server
        started = time.monotonic()
        with self.assertRaises(worker.WorkerAborted):
            self.run_worker(sim, server.url, ["a", "b"], num_episodes=10,
                            max_consecutive_policy_errors=3)
        self.assertLess(time.monotonic() - started, 30)
        saved = self.saved()
        self.assertIn("3 consecutive policy/connection errors", saved["aborted"])
        episodes = saved["tasks"]["a"]["episodes"]
        self.assertNotIn("error", episodes[0])
        self.assertEqual(sum("error" in e for e in episodes), 3)
        self.assertEqual(len(episodes), 4)
        self.assertEqual(self.remaining(), ["b"])

    def test_environment_error_stops_immediately(self):
        sim = FakeSim({"action_type": "qpos", "horizon": 7})

        def broken_reset():
            raise SimulatorEnvironmentError("no Vulkan device")

        sim.reset = broken_reset
        with self.assertRaises(worker.WorkerAborted):
            self.run_worker(sim, f"ws://127.0.0.1:{_free_port()}", ["a", "b"], num_episodes=5)
        saved = self.saved()
        self.assertEqual(saved["tasks"]["a"]["total"], 1)
        self.assertIn("no Vulkan device", saved["aborted"])

    def test_isolated_errors_do_not_stop_the_worker(self):
        sim = FakeSim({"action_type": "qpos", "horizon": 7})
        original_reset = sim.reset
        calls = {"n": 0}

        def flaky_reset():
            calls["n"] += 1
            original_reset()
            if calls["n"] % 2 == 0:  # every other episode fails, e.g. an unsolvable seed
                raise RuntimeError("no solvable seed")

        sim.reset = flaky_reset
        with PolicyServerThread(ChunkPolicy()) as server:
            tasks = self.run_worker(sim, server.url, ["a", "b"], num_episodes=4,
                                    max_consecutive_errors=2)
        self.assertEqual(tasks["a"]["errors"], 2)
        self.assertEqual(tasks["b"]["errors"], 2)
        self.assertNotIn("aborted", self.saved())

    def test_consecutive_errors_stop_the_worker(self):
        sim = FakeSim({"action_type": "qpos", "horizon": 7})

        def failing_reset():
            raise RuntimeError("asset missing")

        sim.reset = failing_reset
        with self.assertRaises(worker.WorkerAborted):
            self.run_worker(sim, f"ws://127.0.0.1:{_free_port()}", ["a", "b", "c"],
                            num_episodes=2, max_consecutive_errors=3)
        saved = self.saved()
        self.assertIn("3 consecutive episode errors", saved["aborted"])
        self.assertEqual([saved["tasks"][t]["total"] for t in ("a", "b")], [2, 1])
        self.assertEqual(self.remaining(), ["c"])

    def test_merge_reports_aborted_workers(self):
        path = os.path.join(self.tmp.name, "w.json")
        results.write_json_atomic(path, {"aborted": "fatal error: boom", "tasks": {
            "a": {"success_rate": 0.0, "successes": 0, "total": 1}}})
        merged = results.merge_results([path], ["a"], 1)
        self.assertFalse(merged["complete"])
        self.assertEqual(merged["aborted_workers"], {path: "fatal error: boom"})

    def test_cli_exits_non_zero_when_aborted(self):
        sim = FakeSim({"action_type": "qpos", "horizon": 7})

        def broken_reset():
            raise SimulatorEnvironmentError("broken")

        sim.reset = broken_reset
        task_queue.write_queue(self.queue, ["a"])
        with patch.object(simulation, "get_controller", return_value=sim), \
                patch.object(simulation, "available", return_value=["fake"]):
            with self.assertRaises(SystemExit) as ctx:
                worker.main(["--sim", "fake", "--policy-url", f"ws://127.0.0.1:{_free_port()}",
                             "--queue", self.queue, "--output", self.out, "--num-episodes", "1"])
        self.assertEqual(ctx.exception.code, worker.EXIT_ABORTED)


class PolicyClientRetryTest(unittest.TestCase):
    def test_reconnect_gives_up_faster_than_first_connect(self):
        with PolicyServerThread(ChunkPolicy()) as server:
            client = SyncPolicyClient(server.url, connect_retries=50,
                                      reconnect_retries=2, retry_interval=0.01)
            client.connect("x")
            client.close()
        attempts = []
        original = client._connect_once

        def counting_connect(instruction):
            attempts.append(1)
            return original(instruction)

        client._connect_once = counting_connect
        with self.assertRaises(ConnectionError):
            client.connect("x")
        self.assertEqual(len(attempts), 2)


if __name__ == "__main__":
    unittest.main()
