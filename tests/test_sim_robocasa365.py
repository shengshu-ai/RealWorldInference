"""RoboCasa365 adapter tests that run without robocasa/robosuite installed."""

import builtins
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

import numpy as np

from controllers import simulation
from controllers.simulation.robocasa365 import controller, egl, task_sets
from controllers.simulation.robocasa365.data_wrapper import (
    ActionWrapper,
    ObservationWrapper,
    VIEW_MAP,
)
from utils.message import Action

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fake_raw_obs(h=4, w=6):
    obs = {}
    for i, key in enumerate(VIEW_MAP):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[0] = 10 * (i + 1)  # mark the first (bottom-up) row
        obs[key] = img
    obs.update({
        "robot0_gripper_qpos": np.array([0.01, -0.01]),
        "robot0_base_to_eef_pos": np.array([1.0, 2.0, 3.0]),
        "robot0_base_to_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_base_pos": np.array([4.0, 5.0, 6.0]),
        "robot0_base_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "robot0_eef_pos": np.array([7.0, 8.0, 9.0]),
        "robot0_eef_quat": np.array([0.5, 0.5, 0.5, 0.5]),
    })
    return obs


def fake_create_action_vector(parts):
    """Stand-in for HybridMobileBase.create_action_vector (env order)."""
    return np.concatenate([
        parts["right"], parts["right_gripper"], parts["base"], parts["torso"],
        [parts["base_mode"]],
    ])


class ObservationWrapperTest(unittest.TestCase):
    def test_base_relative_state_and_flipped_images(self):
        obs = ObservationWrapper.wrap(fake_raw_obs(), flip_images=True)
        self.assertEqual(sorted(obs.images), sorted(VIEW_MAP.values()))
        img = obs.images["cam_agentview_left"]
        self.assertEqual(img.shape, (4, 6, 3))
        self.assertEqual(img.dtype, np.uint8)
        self.assertTrue(img.flags["C_CONTIGUOUS"])
        self.assertEqual(int(img[-1, 0, 0]), 10)  # bottom-up row moved to the bottom
        self.assertEqual(obs.state.dtype, np.float32)
        self.assertEqual(obs.state.shape, (16,))
        np.testing.assert_allclose(obs.state[2:5], [1.0, 2.0, 3.0])

    def test_absolute_state_without_flip(self):
        obs = ObservationWrapper.wrap(fake_raw_obs(), flip_images=False, proprio="absolute")
        self.assertEqual(obs.state.shape, (9,))
        np.testing.assert_allclose(obs.state[2:5], [7.0, 8.0, 9.0])
        self.assertEqual(int(obs.images["cam_eye_in_hand"][0, 0, 0]), 30)

    def test_rejects_bad_proprio_and_missing_keys(self):
        with self.assertRaises(ValueError):
            ObservationWrapper.wrap(fake_raw_obs(), proprio="joint")
        raw = fake_raw_obs()
        del raw["robot0_base_pos"]
        with self.assertRaisesRegex(KeyError, "robot0_base_pos"):
            ObservationWrapper.wrap(raw)


class ActionWrapperTest(unittest.TestCase):
    BASE_MODE = np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    def test_ario_groot_reorders_and_thresholds(self):
        captured = {}

        def factory(parts):
            captured.update(parts)
            return fake_create_action_vector(parts)

        # [base_motion(4), control_mode, eef_pos(3), eef_rot(3), gripper_close]
        a = np.array([0.1, 0.2, 0.3, 0.4, -0.2, 1, 2, 3, 4, 5, 6, 0.3], dtype=np.float32)
        out = ActionWrapper.unwrap(Action(a), 12, self.BASE_MODE, "ario_groot", factory)
        np.testing.assert_allclose(captured["right"], [1, 2, 3, 4, 5, 6])
        np.testing.assert_allclose(captured["base"], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(captured["torso"], [0.4])
        np.testing.assert_allclose(captured["right_gripper"], [1.0])
        self.assertEqual(captured["base_mode"], -1.0)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, [1, 2, 3, 4, 5, 6, 1, 0.1, 0.2, 0.3, 0.4, -1])

        a[11] = -0.01
        a[4] = 0.0
        ActionWrapper.unwrap(Action(a), 12, self.BASE_MODE, "ario_groot", factory)
        np.testing.assert_allclose(captured["right_gripper"], [-1.0])
        self.assertEqual(captured["base_mode"], 1.0)

    def test_ario_groot_errors(self):
        with self.assertRaisesRegex(ValueError, "vec_factory"):
            ActionWrapper.unwrap(Action(np.zeros(12)), 12, self.BASE_MODE, "ario_groot")
        with self.assertRaisesRegex(ValueError, "12-dim"):
            ActionWrapper.unwrap(Action(np.zeros(7)), 12, self.BASE_MODE, "ario_groot",
                                 fake_create_action_vector)
        with self.assertRaisesRegex(ValueError, "env expects 13"):
            ActionWrapper.unwrap(Action(np.zeros(12)), 13, self.BASE_MODE, "ario_groot",
                                 fake_create_action_vector)

    def test_env_layout_passthrough_pad_and_errors(self):
        full = np.arange(12, dtype=np.float32)
        np.testing.assert_allclose(
            ActionWrapper.unwrap(Action(full), 12, self.BASE_MODE, "env"), full)
        arm = np.arange(7, dtype=np.float32)
        out = ActionWrapper.unwrap(Action(arm), 12, self.BASE_MODE, "env")
        np.testing.assert_allclose(out, np.concatenate([arm, self.BASE_MODE]))
        with self.assertRaisesRegex(ValueError, "cannot map a 5-dim"):
            ActionWrapper.unwrap(Action(np.zeros(5)), 12, self.BASE_MODE, "env")
        with self.assertRaisesRegex(ValueError, "action_layout"):
            ActionWrapper.unwrap(Action(full), 12, self.BASE_MODE, "joint")


class EglMappingTest(unittest.TestCase):
    def test_device_id_mapping(self):
        cases = [
            ({}, (None, None)),
            ({"MUJOCO_EGL_DEVICE_ID": "2"}, ("2", "2")),
            ({"CUDA_VISIBLE_DEVICES": "3"}, (None, "0")),
            ({"CUDA_VISIBLE_DEVICES": "3", "MUJOCO_EGL_DEVICE_ID": "0"}, ("3", "0")),
            ({"CUDA_VISIBLE_DEVICES": "3", "MUJOCO_EGL_DEVICE_ID": "3"}, ("3", "0")),
            ({"CUDA_VISIBLE_DEVICES": "4,6", "MUJOCO_EGL_DEVICE_ID": "1"}, ("6", "1")),
            ({"CUDA_VISIBLE_DEVICES": "4,6", "MUJOCO_EGL_DEVICE_ID": "6"}, ("6", "1")),
            ({"CUDA_VISIBLE_DEVICES": "4,6", "MUJOCO_EGL_DEVICE_ID": "9"}, ("9", "9")),
            ({"CUDA_VISIBLE_DEVICES": "GPU-abc", "MUJOCO_EGL_DEVICE_ID": "0"}, ("0", "0")),
        ]
        for env, expected in cases:
            with self.subTest(env=env):
                self.assertEqual(egl.robosuite_egl_device_ids(dict(env)), expected)

    def test_set_egl_device(self):
        env = {"MUJOCO_EGL_DEVICE_ID": "1"}
        egl.set_egl_device("0", env)
        self.assertEqual(env, {"MUJOCO_EGL_DEVICE_ID": "0"})
        egl.set_egl_device(None, env)
        self.assertEqual(env, {})


def _fake_robocasa_modules(v1=True):
    robocasa = types.ModuleType("robocasa")
    robocasa.__path__ = []
    utils = types.ModuleType("robocasa.utils")
    utils.__path__ = []
    registry = types.ModuleType("robocasa.utils.dataset_registry")
    if v1:
        registry.ATOMIC_TASK_DATASETS = {}
    utils.dataset_registry = registry
    robocasa.utils = utils
    return {
        "robocasa": robocasa,
        "robocasa.utils": utils,
        "robocasa.utils.dataset_registry": registry,
    }


class EnsureRobocasaTest(unittest.TestCase):
    def test_import_uses_physical_device_then_restores_logical_device(self):
        for egl_device in ("0", "3"):
            with self.subTest(egl_device=egl_device):
                imported = []
                original_import = builtins.__import__

                def tracking_import(name, *args, **kwargs):
                    if name == "robocasa":
                        imported.append(os.environ.get("MUJOCO_EGL_DEVICE_ID"))
                    return original_import(name, *args, **kwargs)

                with mock.patch.dict(sys.modules, _fake_robocasa_modules()), \
                        mock.patch.object(controller, "_import_done", False), \
                        mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3",
                                                     "MUJOCO_EGL_DEVICE_ID": egl_device}), \
                        mock.patch.object(builtins, "__import__", tracking_import):
                    controller.ensure_robocasa365(None, None)
                    self.assertEqual(imported, ["3"])
                    self.assertEqual(os.environ["MUJOCO_EGL_DEVICE_ID"], "0")

    def test_v02_checkout_is_rejected_and_env_restored(self):
        with mock.patch.dict(sys.modules, _fake_robocasa_modules(v1=False)), \
                mock.patch.object(controller, "_import_done", False), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3",
                                             "MUJOCO_EGL_DEVICE_ID": "0"}):
            with self.assertRaisesRegex(RuntimeError, "v0.2"):
                controller.ensure_robocasa365(None, None)
            self.assertEqual(os.environ["MUJOCO_EGL_DEVICE_ID"], "0")
            self.assertFalse(controller._import_done)

    def test_missing_sdk_raises_import_error_with_hint(self):
        blocked = {name: None for name in _fake_robocasa_modules()}
        with mock.patch.dict(sys.modules, blocked), \
                mock.patch.object(controller, "_import_done", False):
            with self.assertRaisesRegex(ImportError, "robocasa 1.0.1"):
                controller.ensure_robocasa365(None, None)


class FakeRobot:
    def create_action_vector(self, parts):
        return fake_create_action_vector(parts)


class FakeEnv:
    action_dim = 12

    def __init__(self, successes=()):
        self.robots = [FakeRobot()]
        self.successes = list(successes)
        self.actions = []
        self.closed = False

    def reset(self):
        self.actions.clear()

    def step(self, action):
        self.actions.append(np.asarray(action))
        return fake_raw_obs(), 0.0, False, {}

    def _get_observations(self, force_update=False):
        return fake_raw_obs()

    def get_ep_meta(self):
        return {"lang": "close the fridge"}

    def _check_success(self):
        return self.successes.pop(0) if self.successes else False

    def close(self):
        self.closed = True


class ControllerTest(unittest.TestCase):
    def make(self, env, **cfg):
        robot = controller.RoboCasa365Robot({"num_steps_wait": 2, "max_steps": 4, **cfg})
        patches = [
            mock.patch.object(controller, "ensure_robocasa365", lambda *a: None),
            mock.patch.object(robot, "_make_env", lambda: env),
            mock.patch.object(robot, "_resolve_horizon", lambda task: robot._max_steps_default),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return robot

    def test_defaults_match_config_yaml(self):
        cfg = simulation.get_config("robocasa365")
        for key, value in controller.DEFAULTS.items():
            with self.subTest(key=key):
                self.assertEqual(cfg[key], value)
        robot = controller.RoboCasa365Robot({})
        self.assertEqual(robot.action_dim, 12)
        self.assertEqual(robot.action_type, "eef")
        self.assertIsNone(controller.RoboCasa365Robot({"action_layout": "env"}).action_dim)

    def test_unexpanded_paths_are_ignored(self):
        robot = controller.RoboCasa365Robot({"robocasa365_dir": "${ROBOCASA365_DIR}",
                                             "robosuite_dir": ""})
        self.assertIsNone(robot._robocasa_dir)
        self.assertIsNone(robot._robosuite_dir)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            controller.RoboCasa365Robot({"robocasa365_dir": "/nonexistent/robocasa"})

    def test_rejects_bad_config(self):
        for bad in ({"split": "A"}, {"proprio": "joint"}, {"action_layout": "x"},
                    {"base_and_mode_action": [0, -1]}, {"num_steps_wait": -1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                controller.RoboCasa365Robot(bad)

    def test_episode_latches_success(self):
        env = FakeEnv(successes=[False, True, False])
        robot = self.make(env)
        with self.assertRaises(RuntimeError):
            robot.reset()
        robot.set_task("CloseFridge")
        robot.reset()
        self.assertEqual(len(env.actions), 2)  # settle steps
        obs = robot.get_observation()
        self.assertEqual(obs.instruction, "close the fridge")
        self.assertEqual(obs.state.shape, (16,))
        self.assertFalse(robot.is_episode_done())
        row = np.array([0, 0, 0, 0, -1, 0.1, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        robot.publish_action(Action(row))
        self.assertFalse(robot.is_episode_done())
        robot.publish_action(Action(row))
        self.assertTrue(robot.is_episode_done())
        result = robot.get_episode_result()
        self.assertEqual(result["task"], "CloseFridge")
        self.assertEqual(result["episode"], 0)
        self.assertTrue(result["success"])
        self.assertEqual(result["steps"], 2)
        np.testing.assert_allclose(env.actions[-1][:7], [0.1, 0, 0, 0, 0, 0, 1])

    def test_episode_ends_at_horizon_without_success(self):
        robot = self.make(FakeEnv())
        robot.set_task("CloseFridge")
        for episode in range(2):
            robot.reset()
            while not robot.is_episode_done():
                robot.publish_action(Action(np.zeros(12, dtype=np.float32)))
            result = robot.get_episode_result()
            self.assertEqual((result["episode"], result["steps"], result["success"]),
                             (episode, 4, False))

    def test_missing_camera_returns_none_when_required(self):
        env = FakeEnv()
        robot = self.make(env)
        robot.set_task("CloseFridge")
        robot.reset()
        del robot._latest_raw_obs["robot0_eye_in_hand_image"]
        self.assertIsNone(robot.get_observation())
        self.assertEqual(len(robot.get_observation(require_cameras=False).images), 2)
        robot.stop()
        self.assertTrue(env.closed)
        self.assertIsNone(robot.get_observation())


class TaskSetTest(unittest.TestCase):
    RESULTS = {
        "CloseFridge": {"success_rate": 1.0, "successes": 2, "total": 2},
        "OpenDrawer": {"success_rate": 0.0, "successes": 0, "total": 2},
        "MakeTea": {"success_rate": 0.5, "successes": 1, "total": 2},
        "PretrainOnly": {"success_rate": 0.5, "successes": 1, "total": 2},
    }
    SUBSETS = {"CloseFridge": "atomic_seen", "OpenDrawer": "atomic_seen",
               "MakeTea": "composite_unseen"}

    def test_summarize_by_subset(self):
        summary = task_sets.summarize_by_subset(self.RESULTS, subset_map=self.SUBSETS)
        self.assertEqual(list(summary), ["atomic_seen", "composite_unseen", "other"])
        self.assertEqual(summary["atomic_seen"], {
            "success_rate": 0.5, "successes": 2, "total": 4, "num_tasks": 2,
            "tasks": ["CloseFridge", "OpenDrawer"],
        })
        self.assertEqual(summary["other"]["tasks"], ["PretrainOnly"])

    def test_subset_summary_hook(self):
        with mock.patch.object(task_sets, "task_subset_map", lambda *a: self.SUBSETS), \
                mock.patch.object(task_sets, "config_dirs", lambda: (None, None)):
            extra = task_sets.subset_summary(self.RESULTS)
        self.assertEqual(extra["by_subset"]["composite_unseen"]["tasks"], ["MakeTea"])

        def missing(*_):
            raise ImportError("no robocasa")

        with mock.patch.object(task_sets, "task_subset_map", missing), \
                mock.patch.object(task_sets, "config_dirs", lambda: (None, None)):
            extra = task_sets.subset_summary(self.RESULTS)
        self.assertIsNone(extra["by_subset"])
        self.assertIn("no robocasa", extra["by_subset_error"])

    def test_merge_with_extra_summary(self):
        from controllers.simulation.common import results

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.json")
            with open(path, "w") as f:
                json.dump({"tasks": self.RESULTS}, f)
            with mock.patch.object(task_sets, "task_subset_map", lambda *a: self.SUBSETS), \
                    mock.patch.object(task_sets, "config_dirs", lambda: (None, None)):
                merged = results.merge_results([path], sorted(self.RESULTS), 2,
                                               task_sets.subset_summary)
        self.assertTrue(merged["complete"])
        self.assertEqual(merged["by_subset"]["atomic_seen"]["num_tasks"], 2)
        report = task_sets.format_report(merged)
        self.assertIn("[atomic_seen]", report)
        self.assertIn("CloseFridge", report)

    def test_print_tasks_cli(self):
        registry = {"target50": ["CloseFridge", "MakeTea"]}
        out = StringIO()
        with mock.patch.object(task_sets, "task_set_registry", lambda *a: registry), \
                mock.patch.object(task_sets, "config_dirs", lambda: (None, None)), \
                redirect_stdout(out):
            self.assertEqual(task_sets.main(["--print-tasks"]), 0)
            with self.assertRaisesRegex(ValueError, "unknown task_set"):
                task_sets.main(["--print-tasks", "nope"])
        self.assertEqual(out.getvalue(), "TASK\tCloseFridge\nTASK\tMakeTea\n")


class RunEvalScriptTest(unittest.TestCase):
    SCRIPT = os.path.join(REPO_ROOT, "controllers", "simulation", "robocasa365", "run_eval.sh")

    def run_script(self, *args):
        return subprocess.run(["bash", self.SCRIPT, *args], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=60)

    def test_dry_run_multi_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "run")
            proc = self.run_script(
                "--dry-run", "--tasks", "CloseFridge, OpenDrawer", "--num-episodes", "1",
                "--num-workers", "2", "--base-port", "9000", "--split", "target",
                "--policy-cmd", "echo serve --port {port}", "--output-dir", out,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            log = proc.stderr
            self.assertIn("tasks: CloseFridge OpenDrawer", log)
            self.assertIn("CUDA_VISIBLE_DEVICES=1 echo serve --port 9001", log)
            self.assertIn("--policy-url ws://127.0.0.1:9001", log)
            self.assertIn("--set split=target", log)
            self.assertIn("controllers.simulation.common.results", log)
            self.assertIn("--extra-summary controllers.simulation.robocasa365.task_sets:"
                          "subset_summary", log)
            self.assertFalse(os.path.exists(os.path.join(out, "task_queue.txt")))

    def test_rejects_bad_arguments(self):
        for args in (
            ["--tasks", "A", "--num-workers", "2", "--policy-url", "ws://h:1"],
            ["--tasks", "A", "--split", "bad"],
            ["--tasks", "A", "--num-episodes", "0"],
            ["--bogus"],
        ):
            proc = self.run_script("--dry-run", *args)
            self.assertEqual(proc.returncode, 2, (args, proc.stderr))


class RegistryTest(unittest.TestCase):
    def test_discovered_without_importing_robocasa(self):
        self.assertIn("robocasa365", simulation.available())
        code = (
            "import sys\n"
            "from controllers import simulation\n"
            "cls = simulation._load_single_controller('robocasa365')\n"
            "assert cls.__name__ == 'RoboCasa365Robot', cls\n"
            "bad = [m for m in sys.modules if m.split('.')[0] in ('robocasa', 'robosuite', 'mujoco')]\n"
            "assert not bad, bad\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
