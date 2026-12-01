"""RoboTwin adapter tests that run without RoboTwin installed."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from controllers import registry, simulation
from controllers.simulation.robotwin import tasks
from utils.message import Action


def _scipy_available() -> bool:
    try:
        from utils.action_components import _rot_to_mat  # noqa: F401  (imports scipy)

        _rot_to_mat(np.array([0.0, 0.0, 0.0, 1.0]), "xyzw")
    except Exception:
        return False
    return True


HAS_SCIPY = _scipy_available()
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_EEF_TO_OPENCV = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ]
)


def _raw_observation() -> dict:
    return {
        "observation": {
            "head_camera": {
                "rgb": np.zeros((4, 6, 3), dtype=np.uint8),
                "cam2world_gl": np.eye(4, dtype=np.float32),
            },
            "left_camera": {"rgb": np.zeros((2, 3, 3), dtype=np.uint8)},
            "right_camera": {"rgb": np.zeros((2, 3, 3), dtype=np.uint8)},
        },
        "joint_action": {"vector": np.arange(14, dtype=np.float32)},
        "endpose": {
            "left_endpose": [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],
            "left_gripper": 0.4,
            "right_endpose": [4.0, 5.0, 6.0, 0.0, 1.0, 0.0, 0.0],
            "right_gripper": 0.9,
        },
    }


class FakeEnv:
    """Stands in for a RoboTwin task scene after setup_demo()."""

    def __init__(self, success_after=None, step_lim=5):
        self.success_after = success_after
        self.step_lim = step_lim
        self.take_action_cnt = 0
        self.eval_success = False
        self.actions = []
        self.closed = False

    def get_obs(self):
        raw = _raw_observation()
        raw["joint_action"]["vector"] = np.full(14, self.take_action_cnt, dtype=np.float32)
        return raw

    def take_action(self, action, action_type="qpos"):
        self.actions.append((np.asarray(action), action_type))
        self.take_action_cnt += 1
        if self.success_after is not None and self.take_action_cnt >= self.success_after:
            self.eval_success = True

    def close_env(self):
        self.closed = True


def _make_robot(action_type="qpos", **extra):
    from controllers.simulation.robotwin.controller import RoboTwinRobot

    config = {"action_type": action_type, "robotwin_dir": "/nonexistent", **extra}
    return RoboTwinRobot(config)


def _inject_env(robot, env, task="click_bell"):
    robot.set_task(task)
    robot._env = env
    robot._latest_raw_obs = env.get_obs()
    robot._instruction = "press the bell"
    robot._episode_num = 1
    robot._seed = 100000


class TestDataWrapper(unittest.TestCase):
    def test_qpos_observation_and_cameras(self):
        from controllers.simulation.robotwin.data_wrapper import ObservationWrapper

        obs = ObservationWrapper.wrap(_raw_observation(), action_type="qpos")
        self.assertEqual(sorted(obs.images), ["cam_high", "cam_left_wrist", "cam_right_wrist"])
        np.testing.assert_array_equal(obs.state, np.arange(14, dtype=np.float32))
        self.assertEqual(obs.state.dtype, np.float32)
        self.assertNotIn("camera_extrinsic", obs.kwargs)

    def test_head_camera_only(self):
        from controllers.simulation.robotwin.data_wrapper import ObservationWrapper

        raw = _raw_observation()
        del raw["observation"]["left_camera"], raw["observation"]["right_camera"]
        obs = ObservationWrapper.wrap(raw, action_type="qpos")
        self.assertEqual(list(obs.images), ["cam_high"])

    def test_qpos_action_is_passthrough(self):
        from controllers.simulation.robotwin.data_wrapper import ActionWrapper

        row = np.linspace(-1, 1, 14)
        np.testing.assert_array_equal(ActionWrapper.unwrap(Action(action=row), "qpos"), row)

    @unittest.skipUnless(HAS_SCIPY, "utils.action_components needs a working scipy")
    def test_eef_observation_matches_opencv_frames(self):
        from controllers.simulation.robotwin.data_wrapper import ObservationWrapper
        from utils.action_components import _rot_to_mat

        observation = ObservationWrapper.wrap(_raw_observation(), action_type="eef")
        self.assertEqual(observation.state.shape, (16,))
        np.testing.assert_allclose(observation.state[:3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(observation.state[7], 0.4)
        np.testing.assert_allclose(observation.state[8:11], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(observation.state[15], 0.9)
        np.testing.assert_allclose(
            _rot_to_mat(observation.state[3:7], "xyzw"), _EEF_TO_OPENCV, atol=1e-6)
        right_source_rotation = np.diag([1.0, -1.0, -1.0])
        np.testing.assert_allclose(
            _rot_to_mat(observation.state[11:15], "xyzw"),
            right_source_rotation @ _EEF_TO_OPENCV,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            observation.kwargs["camera_extrinsic"], np.diag([1.0, -1.0, -1.0, 1.0]))

    @unittest.skipUnless(HAS_SCIPY, "utils.action_components needs a working scipy")
    def test_eef_action_converts_opencv_axes_back_to_robotwin(self):
        from controllers.simulation.robotwin.data_wrapper import ActionWrapper, ObservationWrapper

        raw = _raw_observation()
        observation = ObservationWrapper.wrap(raw, action_type="eef")
        action = ActionWrapper.unwrap(Action(action=observation.state), action_type="eef")
        expected = np.concatenate([
            raw["endpose"]["left_endpose"], [raw["endpose"]["left_gripper"]],
            raw["endpose"]["right_endpose"], [raw["endpose"]["right_gripper"]],
        ])
        np.testing.assert_allclose(action, expected, atol=1e-6)

    @unittest.skipUnless(HAS_SCIPY, "utils.action_components needs a working scipy")
    def test_eef_round_trip_random_poses(self):
        from controllers.simulation.robotwin import data_wrapper as dw

        rng = np.random.default_rng(0)
        for _ in range(20):
            quat = rng.normal(size=4)
            quat /= np.linalg.norm(quat)
            pose = np.concatenate([rng.normal(size=3), quat, [rng.uniform()]])
            back = dw._opencv_eef_to_robotwin(dw._robotwin_eef_to_opencv(pose))
            np.testing.assert_allclose(back[:3], pose[:3])
            np.testing.assert_allclose(back[7], pose[7])
            # q and -q are the same rotation.
            self.assertAlmostEqual(abs(float(np.dot(back[3:7], pose[3:7]))), 1.0, places=6)

    def test_extrinsic_validation(self):
        from controllers.simulation.robotwin.data_wrapper import _get_head_camera_extrinsic

        raw = _raw_observation()
        raw["observation"]["head_camera"]["cam2world_gl"] = np.eye(3)
        with self.assertRaises(ValueError):
            _get_head_camera_extrinsic(raw)
        del raw["observation"]["head_camera"]["cam2world_gl"]
        with self.assertRaises(KeyError):
            _get_head_camera_extrinsic(raw)
        raw["observation"]["head_camera"]["cam2world_gl"] = np.eye(4)
        np.testing.assert_allclose(
            _get_head_camera_extrinsic(raw), np.diag([1.0, -1.0, -1.0, 1.0]))


class TestDiscovery(unittest.TestCase):
    def test_simulation_lists_robotwin(self):
        self.assertIn("robotwin", simulation.available())

    def test_config_expands_robotwin_dir(self):
        with mock.patch.dict(os.environ, {"ROBOTWIN_DIR": "/opt/RoboTwin"}):
            config = simulation.get_config("robotwin")
        self.assertEqual(config["robotwin_dir"], "/opt/RoboTwin")
        self.assertIn(config["action_type"], ("qpos", "eef"))
        self.assertNotIn("executor", config)

    def test_registry_builds_controller_with_overrides(self):
        robot = registry.get_controller("robotwin", action_type="eef", debug_sim=True)
        from controllers.simulation.robotwin.controller import RoboTwinRobot

        self.assertIsInstance(robot, RoboTwinRobot)
        self.assertEqual(robot.action_dim, 16)
        self.assertEqual(simulation.get_controller("robotwin").action_dim, 14)

    def test_importing_controller_does_not_import_robotwin(self):
        code = (
            "import sys; import controllers.simulation.robotwin.controller; "
            "import controllers.simulation.robotwin.reset_smoke; "
            "bad = [m for m in ('envs', 'sapien', 'torch', 'scipy') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class TestTasks(unittest.TestCase):
    def test_fifty_unique_tasks(self):
        self.assertEqual(len(tasks.ALL_TASKS), 50)
        self.assertEqual(len(set(tasks.ALL_TASKS)), 50)
        self.assertIn("beat_block_hammer", tasks.ALL_TASKS)

    def test_select(self):
        self.assertEqual(tasks.select_tasks([]), list(tasks.ALL_TASKS))
        self.assertEqual(tasks.select_tasks(["click_bell", " lift_pot "]), ["click_bell", "lift_pot"])
        with self.assertRaises(ValueError):
            tasks.select_tasks(["not_a_task"])
        with self.assertRaises(ValueError):
            tasks.select_tasks(["click_bell", "click_bell"])


class TestController(unittest.TestCase):
    def test_config_validation(self):
        with self.assertRaises(ValueError):
            _make_robot(instruction_index=-1)
        with self.assertRaises(ValueError):
            _make_robot(expert_max_seed_attempts=0)
        with self.assertRaises(ValueError):
            _make_robot(instruction_type="other")
        with self.assertRaises(AssertionError):
            _make_robot(action_type="joint")

    def test_reset_requires_task_and_robotwin_dir(self):
        robot = _make_robot()
        with self.assertRaises(RuntimeError):
            robot.reset()
        robot.set_task("click_bell")
        with self.assertRaisesRegex(RuntimeError, "robotwin_dir"):
            robot.reset()
        unexpanded = _make_robot(robotwin_dir="${ROBOTWIN_DIR}")
        unexpanded.set_task("click_bell")
        with self.assertRaisesRegex(RuntimeError, "robotwin_dir"):
            unexpanded.reset()

    def test_no_env_behaviour(self):
        robot = _make_robot()
        self.assertIsNone(robot.get_observation())
        self.assertTrue(robot.is_episode_done())
        with self.assertRaises(RuntimeError):
            robot.publish_action(Action(action=np.zeros(14)))

    def test_qpos_episode_with_fake_env(self):
        robot = _make_robot()
        env = FakeEnv(success_after=3, step_lim=10)
        _inject_env(robot, env)

        obs = robot.get_observation(require_cameras=True)
        self.assertEqual(obs.instruction, "press the bell")
        np.testing.assert_array_equal(obs.state, np.zeros(14))
        steps = 0
        while not robot.is_episode_done():
            robot.publish_action(Action(action=np.full(14, 0.5)))
            steps += 1
        self.assertEqual(steps, 3)
        self.assertEqual(env.actions[0][1], "qpos")
        np.testing.assert_array_equal(robot.get_observation().state, np.full(14, 3.0))
        result = robot.get_episode_result()
        self.assertEqual(result["task"], "click_bell")
        self.assertEqual(result["episode"], 0)
        self.assertTrue(result["success"])
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["seed"], 100000)

        robot.stop()
        self.assertTrue(env.closed)
        self.assertTrue(robot.is_episode_done())

    def test_horizon_ends_episode_without_success(self):
        robot = _make_robot()
        env = FakeEnv(success_after=None, step_lim=4)
        _inject_env(robot, env)
        while not robot.is_episode_done():
            robot.publish_action(Action(action=np.zeros(14)))
        result = robot.get_episode_result()
        self.assertFalse(result["success"])
        self.assertEqual(result["steps"], 4)

    def test_rejects_wrong_action_dim(self):
        robot = _make_robot()
        _inject_env(robot, FakeEnv())
        with self.assertRaises(ValueError):
            robot.publish_action(Action(action=np.zeros(16)))

    @unittest.skipUnless(HAS_SCIPY, "utils.action_components needs a working scipy")
    def test_eef_publish_uses_ee_action_type(self):
        robot = _make_robot("eef")
        env = FakeEnv()
        _inject_env(robot, env)
        obs = robot.get_observation()
        robot.publish_action(Action(action=obs.state))
        sent, action_type = env.actions[0]
        self.assertEqual(action_type, "ee")
        self.assertEqual(sent.shape, (16,))
        np.testing.assert_allclose(sent[:7], [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0], atol=1e-6)

    def test_instruction_index_selects_generated_instruction(self):
        generator = SimpleNamespace(
            generate_episode_descriptions=lambda *args: [
                {"seen": ["first caption", "second caption"], "unseen": ["held out"]}
            ]
        )
        with mock.patch.dict(sys.modules, {"generate_episode_instructions": generator}):
            robot = _make_robot("eef", instruction_type="seen", instruction_index=1)
            robot._task_name = "adjust_bottle"
            self.assertEqual(robot._generate_instruction({"info": {}}), "second caption")

            robot = _make_robot(instruction_type="unseen", instruction_index=None)
            robot._task_name = "adjust_bottle"
            self.assertEqual(robot._generate_instruction({"info": {}}), "held out")

            robot = _make_robot(instruction_index=5)
            robot._task_name = "adjust_bottle"
            with self.assertRaises(IndexError):
                robot._generate_instruction({"info": {}})

    def test_instruction_fallback_when_generator_missing(self):
        with mock.patch.dict(sys.modules, {"generate_episode_instructions": None}):
            robot = _make_robot()
            robot._task_name = "beat_block_hammer"
            self.assertEqual(robot._generate_instruction({"info": {}}),
                             "Perform the beat block hammer task.")

    def test_reset_runs_expert_check_then_eval_scene(self):
        """Drive reset() with stub RoboTwin modules: one rejected seed, then success."""
        created = []

        class StubTask:
            def __init__(self):
                self.index = len(created)
                created.append(self)
                self.closed = False
                self.setup_seed = None
                self.instruction = None
                self.plan_success = True
                self.take_action_cnt = 0
                self.step_lim = 3
                self.eval_success = False

            def setup_demo(self, now_ep_num, seed, is_test, **kwargs):
                self.setup_seed = seed
                self.need_plan = kwargs["need_plan"]

            def play_once(self):
                return {"info": {"seed": self.setup_seed}}

            def check_success(self):
                return self.setup_seed != 100000  # first seed is "unsolvable"

            def set_instruction(self, instruction):
                self.instruction = instruction

            def get_obs(self):
                return _raw_observation()

            def close_env(self):
                self.closed = True

        class UnStableError(Exception):
            pass

        stub_modules = {
            "envs": SimpleNamespace(CONFIGS_PATH="/unused"),
            "envs.utils": SimpleNamespace(),
            "envs.utils.create_actor": SimpleNamespace(UnStableError=UnStableError),
            "envs.click_bell": SimpleNamespace(click_bell=StubTask),
            "generate_episode_instructions": SimpleNamespace(
                generate_episode_descriptions=lambda *a: [{"seen": ["press it"]}]),
        }
        from controllers.simulation.robotwin import controller as ctl

        robot = _make_robot(expert_max_seed_attempts=3)
        robot._env_args = {}
        robot.set_task("click_bell")
        with mock.patch.dict(sys.modules, stub_modules), \
                mock.patch.object(ctl, "_ensure_robotwin"), \
                mock.patch.object(ctl.RoboTwinRobot, "_release_gpu_memory"):
            robot.reset()
            self.assertEqual([t.setup_seed for t in created], [100000, 100001, 100001])
            self.assertTrue(created[0].closed and created[1].closed)
            self.assertFalse(created[2].closed)
            self.assertFalse(created[2].need_plan)
            self.assertEqual(created[2].instruction, "press it")
            self.assertEqual(robot.get_observation().instruction, "press it")
            self.assertEqual(robot.get_episode_result()["seed"], 100001)

            # Next reset closes the eval scene and continues from the next seed.
            robot._expert_max_seed_attempts = 1
            created[3:] = []
            robot._seed_counter = 100000  # force the unsolvable seed
            with self.assertRaisesRegex(RuntimeError, "no solvable RoboTwin seed"):
                robot.reset()
            self.assertTrue(created[2].closed)

    def test_rollout_scene_inherits_state_set_in_play_once(self):
        """Tasks that set arm_tag/origin_z only in play_once must still score rollouts."""
        created = []

        class PlayOnceStateTask:
            """Mimics open_laptop / put_object_cabinet at the supported RoboTwin commit."""

            def __init__(self):
                created.append(self)
                self.plan_success = True

            def setup_demo(self, now_ep_num, seed, is_test, **kwargs):
                self.seed = seed

            def play_once(self):
                self.arm_tag = "left"
                self.origin_z = 0.75
                return {"info": {}}

            def check_success(self):
                # Raises AttributeError on a scene where play_once() never ran.
                return self.arm_tag == "left" and self.origin_z > 0

            def set_instruction(self, instruction):
                pass

            def get_obs(self):
                return _raw_observation()

            def close_env(self):
                pass

        class SetupStateTask(PlayOnceStateTask):
            """A task that already computes the state during setup keeps its own value."""

            def setup_demo(self, now_ep_num, seed, is_test, **kwargs):
                super().setup_demo(now_ep_num, seed, is_test, **kwargs)
                self.arm_tag = "right"

            def play_once(self):
                self.arm_tag = "left"
                return {"info": {}}

            def check_success(self):
                return True

        from controllers.simulation.robotwin import controller as ctl

        for name, cls, expected in (
            ("open_laptop", PlayOnceStateTask, {"arm_tag": "left", "origin_z": 0.75}),
            ("click_bell", SetupStateTask, {"arm_tag": "right"}),
        ):
            created.clear()
            stub_modules = {
                "envs": SimpleNamespace(CONFIGS_PATH="/unused"),
                "envs.utils": SimpleNamespace(),
                "envs.utils.create_actor": SimpleNamespace(UnStableError=type("U", (Exception,), {})),
                f"envs.{name}": SimpleNamespace(**{name: cls}),
                "generate_episode_instructions": SimpleNamespace(
                    generate_episode_descriptions=lambda *a: [{"seen": ["go"]}]),
            }
            robot = _make_robot(expert_max_seed_attempts=1)
            robot._env_args = {}
            robot.set_task(name)
            with mock.patch.dict(sys.modules, stub_modules), \
                    mock.patch.object(ctl, "_ensure_robotwin"), \
                    mock.patch.object(ctl.RoboTwinRobot, "_release_gpu_memory"):
                robot.reset()
            rollout = created[-1]
            self.assertEqual(len(created), 2, name)
            for attr, value in expected.items():
                self.assertEqual(getattr(rollout, attr), value, f"{name}.{attr}")
            self.assertTrue(rollout.check_success(), name)

    def test_reset_does_not_retry_import_errors(self):
        """A missing dependency fails every seed, so reset() must not loop on it."""
        attempts = []

        class BrokenTask:
            def __init__(self):
                attempts.append(1)
                raise ImportError("cannot import name 'CuroboPlanner'")

        stub_modules = {
            "envs": SimpleNamespace(CONFIGS_PATH="/unused"),
            "envs.utils": SimpleNamespace(),
            "envs.utils.create_actor": SimpleNamespace(UnStableError=type("U", (Exception,), {})),
            "envs.click_bell": SimpleNamespace(click_bell=BrokenTask),
        }
        from controllers.simulation.robotwin import controller as ctl

        robot = _make_robot(expert_max_seed_attempts=None)
        robot._env_args = {}
        robot.set_task("click_bell")
        with mock.patch.dict(sys.modules, stub_modules), \
                mock.patch.object(ctl, "_ensure_robotwin"), \
                mock.patch.object(ctl.RoboTwinRobot, "_release_gpu_memory"):
            with self.assertRaisesRegex(ImportError, "CuroboPlanner"):
                robot.reset()
        self.assertEqual(len(attempts), 1)

    def test_reset_stops_on_repeated_identical_errors(self):
        """An environment failure (e.g. no Vulkan device) repeats for every seed."""
        attempts = []

        class NoRenderer:
            def __init__(self):
                attempts.append(1)
                raise RuntimeError("vk::PhysicalDevice::createDeviceUnique: ErrorExtensionNotPresent")

        stub_modules = {
            "envs": SimpleNamespace(CONFIGS_PATH="/unused"),
            "envs.utils": SimpleNamespace(),
            "envs.utils.create_actor": SimpleNamespace(UnStableError=type("U", (Exception,), {})),
            "envs.click_bell": SimpleNamespace(click_bell=NoRenderer),
        }
        from controllers.simulation.robotwin import controller as ctl

        robot = _make_robot(expert_max_seed_attempts=None)
        robot._env_args = {}
        robot.set_task("click_bell")
        with mock.patch.dict(sys.modules, stub_modules), \
                mock.patch.object(ctl, "_ensure_robotwin"), \
                mock.patch.object(ctl.RoboTwinRobot, "_release_gpu_memory"):
            with self.assertRaisesRegex(RuntimeError, "environment problem.*ErrorExtensionNotPresent"):
                robot.reset()
        self.assertEqual(len(attempts), ctl._MAX_IDENTICAL_SEED_ERRORS)


if __name__ == "__main__":
    unittest.main()
