"""RoboDojo bridge converters, forwarding, batch routing and result merging."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from controllers import simulation
from controllers.simulation.common.policy_client import SyncPolicyClient
from controllers.simulation.robodojo import bridge as rd
from controllers.simulation.robodojo import results, ws_server
from policy.policies import base_policy
from utils import message

from tests.test_sim_common import PolicyServerThread


def make_state():
    return {
        "left_arm_joint_state": np.arange(6, dtype=np.float32),
        "left_ee_joint_state": np.array([0.5], dtype=np.float32),
        "right_arm_joint_state": np.arange(6, 12, dtype=np.float32),
        "right_ee_joint_state": np.array([0.25], dtype=np.float32),
        # [x, y, z, qw, qx, qy, qz]
        "left_ee_pose": np.array([1, 2, 3, 0.9, 0.1, 0.2, 0.3], dtype=np.float32),
        "right_ee_pose": np.array([4, 5, 6, 0.8, 0.4, 0.5, 0.6], dtype=np.float32),
    }


def make_obs(instruction="stack the bowls", value=0, env_idx=None):
    image = np.full((4, 4, 3), value, dtype=np.uint8)
    obs = {
        "vision": {
            "cam_head": {"color": image},
            "cam_left_wrist": {"color": image},
            "cam_right_wrist": {"color": image},
        },
        "state": make_state(),
        "instruction": instruction,
    }
    if env_idx is not None:
        obs["env_idx"] = env_idx
    return obs


class RecordingPolicy(base_policy.BasePolicy):
    def __init__(self, dim=16, chunk=2, wire=None):
        self.dim = dim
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
        row = np.arange(self.dim, dtype=np.float32)
        return message.Action(np.stack([row + i for i in range(self.chunk)]))


def fast_client(url):
    return SyncPolicyClient(url, connect_retries=50, retry_interval=0.05)


class ConverterTest(unittest.TestCase):
    def test_ee_state_reorders_wxyz_to_xyzw(self):
        state = rd.state_from_robodojo(make_state(), "ee")
        self.assertEqual(state.shape, (16,))
        np.testing.assert_allclose(state[:8], [1, 2, 3, 0.1, 0.2, 0.3, 0.9, 0.5], rtol=1e-6)
        np.testing.assert_allclose(state[8:], [4, 5, 6, 0.4, 0.5, 0.6, 0.8, 0.25], rtol=1e-6)

    def test_joint_state_layout(self):
        state = rd.state_from_robodojo(make_state(), "joint")
        np.testing.assert_allclose(state, [*range(6), 0.5, *range(6, 12), 0.25])

    def test_ee_round_trip(self):
        state = rd.state_from_robodojo(make_state(), "ee")
        (item,) = rd.actions_to_robodojo(state.astype(np.float64), "ee")
        for key in ("left_ee_pose", "right_ee_pose", "left_ee_joint_state"):
            np.testing.assert_allclose(item[key], make_state()[key], rtol=1e-6)

    def test_action_validation(self):
        with self.assertRaises(ValueError):
            rd.actions_to_robodojo(np.zeros((2, 15)), "ee")
        with self.assertRaises(TypeError):
            rd.actions_to_robodojo(np.zeros((2, 14), dtype=np.int64), "joint")
        with self.assertRaises(ValueError):
            rd.actions_to_robodojo(np.full((1, 14), np.nan), "joint")
        with self.assertRaises(ValueError):
            rd.state_from_robodojo(make_state(), "eef")
        chunk = rd.actions_to_robodojo(np.zeros((3, 14)), "joint")
        self.assertEqual(len(chunk), 3)
        self.assertEqual(chunk[0]["left_arm_joint_state"].shape, (6,))

    def test_observation_conversion(self):
        obs = rd.observation_from_robodojo(make_obs(), None, "joint")
        self.assertEqual(sorted(obs.images), ["cam_high", "cam_left_wrist", "cam_right_wrist"])
        self.assertEqual(obs.instruction, "stack the bowls")
        bad = make_obs()
        del bad["vision"]["cam_head"]
        with self.assertRaises(ValueError):
            rd.observation_from_robodojo(bad, None, "joint")


class ViewMapTest(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(rd.load_view_map(None), rd.DEFAULT_VIEW_MAP)
        self.assertEqual(rd.load_view_map('{"cam_head": "head"}'), {"cam_head": "head"})
        self.assertEqual(rd.load_view_map("cam_head: head"), {"cam_head": "head"})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "views.yaml")
            Path(path).write_text("cam_head: top\ncam_left_wrist: left\n")
            self.assertEqual(rd.load_view_map(path), {"cam_head": "top", "cam_left_wrist": "left"})

    def test_rejects_bad_maps(self):
        for value in ({}, {"a": "x", "b": "x"}, {"a": ""}, "[1, 2]"):
            with self.assertRaises(ValueError):
                rd.load_view_map(value)
        with self.assertRaises(TypeError):
            rd.load_view_map(3)


class BridgeForwardingTest(unittest.TestCase):
    def test_forwards_and_resets_sessions(self):
        policy = RecordingPolicy(dim=16, chunk=2)
        with PolicyServerThread(policy) as server:
            bridge = rd.RoboDojoBridge(action_type="ee", client=fast_client(server.url))
            bridge.reset()
            bridge.update_obs(make_obs("first task"))
            actions = bridge.get_action()
            self.assertEqual(len(actions), 2)
            self.assertEqual(
                sorted(actions[0]),
                ["left_ee_joint_state", "left_ee_pose", "right_ee_joint_state", "right_ee_pose"],
            )
            # Policy row 0 is arange(16): left pose xyzw [0..6] -> wxyz.
            np.testing.assert_allclose(actions[0]["left_ee_pose"], [0, 1, 2, 6, 3, 4, 5])
            np.testing.assert_allclose(actions[0]["right_ee_pose"], [8, 9, 10, 14, 11, 12, 13])
            np.testing.assert_allclose(actions[1]["left_ee_joint_state"], [8])

            bridge.update_obs(make_obs("first task"))
            bridge.get_action()
            self.assertEqual(policy.resets, 1)
            self.assertEqual(policy.instructions, ["first task"])

            seen = policy.observations[0]
            self.assertEqual(seen.images["cam_high"].shape, (1, 4, 4, 3))
            np.testing.assert_allclose(seen.state, rd.state_from_robodojo(make_state(), "ee"))

            bridge.reset()
            bridge.update_obs(make_obs("second task"))
            bridge.get_action()
            self.assertEqual(policy.resets, 2)
            self.assertEqual(policy.instructions, ["first task", "second task"])
            bridge.close()

    def test_get_action_requires_obs(self):
        bridge = rd.RoboDojoBridge(client=fast_client("ws://127.0.0.1:1"))
        with self.assertRaises(RuntimeError):
            bridge.get_action()

    def test_video_history_across_requests(self):
        wire = message.WireConfig(image_format="raw", video_length=3)
        policy = RecordingPolicy(dim=14, chunk=1, wire=wire)
        with PolicyServerThread(policy) as server:
            bridge = rd.RoboDojoBridge(action_type="joint", client=fast_client(server.url))
            for value in range(4):
                bridge.update_obs(make_obs(value=value))
                bridge.get_action()
            lengths = [o.images["cam_high"].shape[0] for o in policy.observations]
            self.assertEqual(lengths, [1, 2, 3, 3])
            self.assertEqual(int(policy.observations[-1].images["cam_high"][0, 0, 0, 0]), 1)
            bridge.reset()
            bridge.update_obs(make_obs(value=9))
            bridge.get_action()
            self.assertEqual(policy.observations[-1].images["cam_high"].shape[0], 1)
            bridge.close()

    def test_post_action_frames_follow_video_action_rate(self):
        # demo_policy calls update_obs once after every executed action.
        wire = message.WireConfig(image_format="raw", video_length=3, video_action_rate=2)
        policy = RecordingPolicy(dim=14, chunk=4, wire=wire)
        with PolicyServerThread(policy) as server:
            bridge = rd.RoboDojoBridge(action_type="joint", client=fast_client(server.url))
            bridge.update_obs(make_obs(value=0))
            bridge.get_action()
            for value in (1, 2, 3, 4):  # one observation per executed action
                bridge.update_obs(make_obs(value=value))
            bridge.get_action()
            frames = [o.images["cam_high"][:, 0, 0, 0].tolist() for o in policy.observations]
            self.assertEqual(frames, [[0], [0, 2, 4]])
            bridge.close()

    def test_uneven_chunk_warns_once_about_frame_lag(self):
        wire = message.WireConfig(image_format="raw", video_length=3, video_action_rate=3)
        policy = RecordingPolicy(dim=14, chunk=5, wire=wire)
        with PolicyServerThread(policy) as server:
            bridge = rd.RoboDojoBridge(action_type="joint", client=fast_client(server.url))
            bridge.update_obs(make_obs(value=0))
            with self.assertNoLogs(rd.logger, "WARNING"):
                bridge.get_action()
            for value in range(1, 6):
                bridge.update_obs(make_obs(value=value))
            with self.assertLogs(rd.logger, "WARNING") as logs:
                bridge.get_action()
            self.assertEqual(len(logs.records), 1)
            text = logs.records[0].getMessage()
            self.assertIn("chunk length 5 is not a multiple of video_action_rate 3", text)
            self.assertIn("2 step(s) older than the state", text)
            self.assertEqual(bridge.frame_lag_steps, 2)
            # History stays evenly spaced: steps 0 and 3, not the current step 5.
            self.assertEqual(
                policy.observations[-1].images["cam_high"][:, 0, 0, 0].tolist(), [0, 3])
            for value in range(6, 11):
                bridge.update_obs(make_obs(value=value))
            with self.assertNoLogs(rd.logger, "WARNING"):
                bridge.get_action()
            self.assertEqual(bridge.frame_lag_steps, 1)
            for value in range(11, 17):  # a chunk of 6 is a multiple of 3
                bridge.update_obs(make_obs(value=value))
            with self.assertNoLogs(rd.logger, "WARNING"):
                bridge.get_action()
            self.assertEqual(bridge.frame_lag_steps, 1)
            bridge.close()

    def test_unbounded_history_sends_frames_since_last_request(self):
        wire = message.WireConfig(image_format="raw", video_length=-1)
        policy = RecordingPolicy(dim=14, chunk=2, wire=wire)
        with PolicyServerThread(policy) as server:
            bridge = rd.RoboDojoBridge(action_type="joint", client=fast_client(server.url))
            bridge.update_obs(make_obs(value=0))
            bridge.get_action()
            bridge.update_obs(make_obs(value=1))
            bridge.update_obs(make_obs(value=2))
            bridge.get_action()
            frames = [o.images["cam_high"][:, 0, 0, 0].tolist() for o in policy.observations]
            self.assertEqual(frames, [[0], [1, 2]])
            bridge.close()

    def test_unsupported_config(self):
        with self.assertRaises(ValueError):
            rd.RoboDojoBridge("ws://x:1", env_cfg="other")
        with self.assertRaises(ValueError):
            rd.RoboDojoBridge("ws://x:1", action_type="qpos")
        with self.assertRaises(ValueError):
            rd.RoboDojoBridge()


class BatchBridgeTest(unittest.TestCase):
    def test_routes_by_env_idx(self):
        policies = [RecordingPolicy(dim=14, chunk=3) for _ in range(2)]
        with PolicyServerThread(policies[0]) as s0, PolicyServerThread(policies[1]) as s1:
            batch = rd.RoboDojoBatchBridge([
                rd.RoboDojoBridge(action_type="joint", client=fast_client(s0.url)),
                rd.RoboDojoBridge(action_type="joint", client=fast_client(s1.url)),
            ])
            batch.reset()
            batch.update_obs_batch([make_obs("env one", env_idx=1), make_obs("env zero", env_idx=0)])
            actions = batch.get_action_batch([1, 0])
            self.assertEqual([len(chunk) for chunk in actions], [3, 3])
            self.assertEqual(policies[0].instructions, ["env zero"])
            self.assertEqual(policies[1].instructions, ["env one"])
            with self.assertRaises(ValueError):
                batch.get_action_batch([0, 0])
            with self.assertRaises(ValueError):
                batch.update_obs_batch([make_obs(env_idx=2)])
            batch.reset()
            batch.update_obs_batch([make_obs("again", env_idx=0)])
            batch.get_action_batch([0])
            self.assertEqual(policies[0].resets, 2)
            self.assertEqual(policies[1].resets, 1)
            batch.close()


class WsServerArgsTest(unittest.TestCase):
    def test_policy_url_count_must_match_envs(self):
        from contextlib import ExitStack

        parser = ws_server.build_parser()
        with ExitStack() as stack:
            args = parser.parse_args(["--policy-url", "ws://a:1", "--num-envs", "2"])
            with self.assertRaises(ValueError):
                ws_server.build_model(args, stack)
            args = parser.parse_args(["--policy-url", "ws://a:1,ws://a:1", "--num-envs", "2"])
            with self.assertRaises(ValueError):
                ws_server.build_model(args, stack)
            args = parser.parse_args(
                ["--policy-url", "ws://a:1", "--policy-url", "ws://a:2", "--num-envs", "2"]
            )
            model = ws_server.build_model(args, stack)
            self.assertIsInstance(model, rd.RoboDojoBatchBridge)
            args = parser.parse_args(["--policy-url", "ws://a:1"])
            self.assertIsInstance(ws_server.build_model(args, stack), rd.RoboDojoBridge)

    def test_missing_xpolicylab(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                ws_server.load_policy_server(tmp)
        with self.assertRaises(RuntimeError):
            ws_server.load_policy_server(None)


class ResultsTest(unittest.TestCase):
    def _result(self, root, name, successes, total, score):
        path = Path(root) / name / "_result.json"
        path.parent.mkdir(parents=True)
        details = {str(i): {"success": i < successes} for i in range(total)}
        path.write_text(json.dumps({
            "details": details, "eval_time": total,
            "success_rate": successes / total, "score": score,
        }))
        return path

    def test_merge_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self._result(tmp, "a", 2, 4, 0.5)
            b = self._result(tmp, "b", 1, 2, 1.0)
            self.assertIsNone(results.validate_official_result(a, 4))
            self.assertIn("does not match", results.validate_official_result(a, 5))
            self.assertIsNotNone(results.validate_official_result(Path(tmp) / "nope.json", 1))

            base = {"worker": 0, "exit_code": 0, "canonical_task": "t", "variant": "standard"}
            rows = [
                {**base, "task": "a", "seed": 0, "dimension": "open", "episodes": 4,
                 "status": "failed", "result_path": str(Path(tmp) / "missing.json")},
                # A later record for the same task/seed wins (resume).
                {**base, "task": "a", "seed": 0, "dimension": "open", "episodes": 4,
                 "status": "completed", "result_path": str(a)},
                {**base, "task": "b", "seed": 0, "dimension": "memory", "episodes": 2,
                 "status": "completed", "result_path": str(b)},
            ]
            manifest = Path(tmp) / "official_results.jsonl"
            manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
            summary = results.merge(Path(tmp))
            self.assertEqual(summary["num_items"], 2)
            self.assertEqual(summary["num_failed_items"], 0)
            self.assertEqual((summary["successes"], summary["total_episodes"]), (3, 6))
            # Mean over dimensions: (0.5 + 0.5) / 2.
            self.assertAlmostEqual(summary["success_rate"], 0.5)
            self.assertAlmostEqual(summary["average_score"], 0.75)
            self.assertAlmostEqual(summary["episode_weighted_success_rate"], 0.5)
            self.assertTrue((Path(tmp) / "results_merged.json").is_file())
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(results.main(["--bench-dir", tmp]), 0)
            self.assertIn("RoboDojo: 3/6", out.getvalue())

    def test_missing_result_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "official_results.jsonl"
            manifest.write_text(json.dumps({
                "worker": 0, "task": "a", "seed": 0, "dimension": "open", "episodes": 1,
                "status": "completed", "exit_code": 0, "result_path": str(Path(tmp) / "x"),
            }) + "\n")
            summary = results.merge(Path(tmp))
            self.assertEqual(summary["num_failed_items"], 1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(results.main(["--bench-dir", tmp]), 1)


RUN_EVAL = Path(__file__).resolve().parents[1] / "controllers/simulation/robodojo/run_eval.sh"


@unittest.skipUnless(shutil.which("flock"), "run_eval.sh needs bash >= 4 and flock")
class RunEvalDryRunTest(unittest.TestCase):
    def _run(self, *args):
        env = {k: v for k, v in os.environ.items()
               if k not in ("ROBODOJO_ROOT", "ROBODOJO_SIM_ENV")}
        return subprocess.run(
            ["/bin/bash", str(RUN_EVAL), *args], env=env,
            capture_output=True, text=True, timeout=120,
        )

    def test_help(self):
        proc = self._run("--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--policy-cmd", proc.stdout)

    def test_multi_worker_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            proc = self._run(
                "--dry-run", "--tasks", "a,b", "--seeds", "0,1", "--num-workers", "2",
                "--num-envs", "2", "--policy-cmd", "echo serve --port {port}",
                "--output-dir", str(out),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("echo serve --port 8768", proc.stderr)
            commands = (out / "commands.sh").read_text()
            self.assertNotRegex(commands, r"(?m)^env ")
            self.assertIn("--policy-url ws://127.0.0.1:8767\\,ws://127.0.0.1:8768", commands)
            self.assertEqual(commands.count("/usr/bin/env ROBODOJO_RUN_ID="), 4)
            rows = [json.loads(line) for line in
                    (out / "official_results.jsonl").read_text().splitlines()]
            self.assertEqual(sorted((r["task"], r["seed"]) for r in rows),
                             [("a", 0), ("a", 1), ("b", 0), ("b", 1)])
            self.assertTrue(all(r["status"] == "dry_run" for r in rows))
            merged = json.loads((out / "results_merged.json").read_text())
            self.assertEqual(merged["num_dry_run_items"], 4)


class RegistryTest(unittest.TestCase):
    def test_robodojo_is_not_a_controller(self):
        self.assertNotIn("robodojo", simulation.available())


if __name__ == "__main__":
    unittest.main()
