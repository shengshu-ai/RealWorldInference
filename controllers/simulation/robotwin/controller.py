"""RoboTwin 2.0 SAPIEN simulator exposed as a SimulationRobot."""

from __future__ import annotations

import gc
import importlib
import os
import sys
import time
from typing import Any, Dict, Optional

import numpy as np

from controllers.simulation.controller import SimulationRobot, SimulatorEnvironmentError
from utils.logging_utils import setup_logger
from utils.message import Action, Observation

from .data_wrapper import ActionWrapper, ObservationWrapper

logger = setup_logger("RoboTwinController")

_INSTALL_HINT = (
    "Install RoboTwin 2.0 (https://github.com/RoboTwin-Platform/RoboTwin), "
    "download its assets and set ROBOTWIN_DIR (or --set robotwin_dir=...) "
    "to the checkout; see controllers/simulation/robotwin/README.md."
)
_ACTION_DIMS = {"qpos": 14, "eef": 16}


def _ensure_robotwin(robotwin_dir: Optional[str]) -> None:
    """Put the RoboTwin checkout on sys.path and check that ``envs`` imports."""
    if not robotwin_dir or "${" in str(robotwin_dir) or not os.path.isdir(robotwin_dir):
        raise RuntimeError(f"robotwin_dir is not a directory: {robotwin_dir!r}. {_INSTALL_HINT}")
    robotwin_dir = os.path.abspath(robotwin_dir)
    for path in (
        robotwin_dir,
        os.path.join(robotwin_dir, "policy"),
        os.path.join(robotwin_dir, "description", "utils"),
    ):
        if path not in sys.path:
            sys.path.insert(0, path)
    if os.path.abspath(os.getcwd()) != robotwin_dir:
        logger.warning(
            "cwd is %s, not robotwin_dir %s; RoboTwin resolves assets relative "
            "to the cwd and may fail to load them",
            os.getcwd(), robotwin_dir,
        )
    try:
        importlib.import_module("envs")
    except ImportError as exc:
        raise ImportError(f"Cannot import RoboTwin 'envs' from {robotwin_dir}. {_INSTALL_HINT}") from exc


# Consecutive identical non-seed errors before reset() gives up.
_MAX_IDENTICAL_SEED_ERRORS = 3

# Episode state that some RoboTwin tasks compute only inside play_once() yet
# read in check_success(), which take_action() calls on every step. At the
# supported commit this affects open_laptop and place_object_scale (arm_tag) and
# put_object_cabinet (arm_tag, origin_z). The policy rollout scene skips
# play_once(), so these values are carried over from the expert scene, which
# was built from the same seed and computes them before moving anything.
# Tasks that already set them during setup keep their own values.
_EXPERT_STATE_ATTRS = ("arm_tag", "origin_z")

class RoboTwinRobot(SimulationRobot):
    """RoboTwin task scenes with an expert-solvability check before every episode."""

    def __init__(self, config: Dict[str, Any], in_collect: bool = False):
        super().__init__(config, in_collect)
        self.action_dim = _ACTION_DIMS[self.action_type]

        self._robotwin_dir = config.get("robotwin_dir")
        self._task_config_name = config.get("task_config", "demo_clean")
        self._instruction_type = config.get("instruction_type", "seen")
        if self._instruction_type not in ("seen", "unseen"):
            raise ValueError(
                f"instruction_type must be 'seen' or 'unseen', got {self._instruction_type!r}"
            )
        self._instruction_index = config.get("instruction_index")
        if self._instruction_index is not None:
            self._instruction_index = int(self._instruction_index)
            if self._instruction_index < 0:
                raise ValueError("instruction_index must be non-negative or unset")
        self._base_seed = int(config.get("base_seed", 100000))
        self._expert_max_seed_attempts = config.get("expert_max_seed_attempts")
        if self._expert_max_seed_attempts is not None:
            self._expert_max_seed_attempts = int(self._expert_max_seed_attempts)
            if self._expert_max_seed_attempts < 1:
                raise ValueError("expert_max_seed_attempts must be >= 1 or unset")

        # Populated lazily on the first reset().
        self._env = None
        self._env_args: Optional[Dict[str, Any]] = None
        self._task_name: Optional[str] = None
        self._seed_counter = self._base_seed
        self._seed: Optional[int] = None
        self._episode_num = 0
        self._instruction: Optional[str] = None
        self._step_count = 0
        self._latest_raw_obs = None

    def set_task(self, task_name: str) -> None:
        """Select a task; seeds restart at ``base_seed``."""
        self._task_name = task_name
        self._seed_counter = self._base_seed
        self._episode_num = 0
        logger.info("Task: %s, base_seed=%d", task_name, self._base_seed)

    def reset(self) -> None:
        """Find an expert-solvable seed, generate an instruction and build the eval scene."""
        if self._task_name is None:
            raise RuntimeError("Call set_task() before reset()")

        # RoboTwin is imported lazily: SAPIEN initializes the GPU on import.
        _ensure_robotwin(self._robotwin_dir)
        if self._env_args is None:
            self._env_args = self._load_env_args()

        # RoboTwin keeps several GiB of CUDA resources per scene, so drop the
        # previous scene before building the expert-check scene.
        if self._env is not None:
            previous_env = self._env
            self._env = None
            self._close_env(previous_env, "previous evaluation")
            previous_env = None
            self._release_gpu_memory("previous evaluation")

        from envs.utils.create_actor import UnStableError

        self._env_args["task_name"] = self._task_name
        self._env_args["need_plan"] = True

        episode_info = None
        expert_state = {}
        attempt = 0
        last_error = None
        repeated_errors = 0
        while True:
            attempt += 1
            seed = self._seed_counter
            self._seed_counter += 1
            env = None
            started_at = time.monotonic()
            logger.info("Expert seed check start: attempt=%d seed=%d", attempt, seed)
            try:
                env = self._create_env()
                env.setup_demo(now_ep_num=self._episode_num, seed=seed,
                               is_test=True, **self._env_args)
                episode_info = env.play_once()
                plan_success = bool(env.plan_success)
                task_success = bool(env.check_success())
                elapsed = time.monotonic() - started_at
                if plan_success and task_success:
                    logger.info("Expert seed check passed: attempt=%d seed=%d elapsed=%.1fs",
                                attempt, seed, elapsed)
                    expert_state = {name: getattr(env, name) for name in _EXPERT_STATE_ATTRS
                                    if hasattr(env, name)}
                    break
                logger.warning(
                    "Expert seed rejected: attempt=%d seed=%d plan_success=%s "
                    "task_success=%s elapsed=%.1fs",
                    attempt, seed, plan_success, task_success, elapsed,
                )
            except ImportError:
                # A broken install (e.g. curobo missing) fails for every seed;
                # retrying would loop forever when expert_max_seed_attempts is unset.
                raise
            except UnStableError as exc:
                logger.warning("Expert seed unstable: attempt=%d seed=%d elapsed=%.1fs: %s",
                               attempt, seed, time.monotonic() - started_at, exc, exc_info=True)
            except Exception as exc:
                logger.exception("Expert seed failed: attempt=%d seed=%d elapsed=%.1fs",
                                 attempt, seed, time.monotonic() - started_at)
                # Infrastructure failures (e.g. no Vulkan device) repeat
                # identically for every seed; stop instead of burning seeds.
                error = f"{type(exc).__name__}: {exc}"
                repeated_errors = repeated_errors + 1 if error == last_error else 1
                last_error = error
                if repeated_errors >= _MAX_IDENTICAL_SEED_ERRORS:
                    raise SimulatorEnvironmentError(
                        f"RoboTwin failed identically for {repeated_errors} consecutive "
                        f"seeds; this is an environment problem, not a bad seed: {error}"
                    ) from exc
            else:
                repeated_errors = 0
                last_error = None
            finally:
                expert_env = env
                env = None
                if expert_env is not None:
                    self._close_env(expert_env, f"expert check seed={seed}")
                    expert_env = None
                    self._release_gpu_memory(f"expert check seed={seed}")

            if (self._expert_max_seed_attempts is not None
                    and attempt >= self._expert_max_seed_attempts):
                raise RuntimeError(
                    f"no solvable RoboTwin seed for {self._task_name} after {attempt} "
                    f"attempts (seeds {seed - attempt + 1}..{seed})"
                )

        self._instruction = self._generate_instruction(episode_info)

        # Rebuild the same seed without planning for the policy rollout.
        self._env_args["need_plan"] = False
        self._env_args["render_freq"] = 0
        self._env_args["save_data"] = False
        self._env_args["collect_data"] = False
        self._env_args["eval_video_log"] = False

        self._env = self._create_env()
        self._env.setup_demo(now_ep_num=self._episode_num, seed=seed,
                             is_test=True, **self._env_args)
        for name, value in expert_state.items():
            if not hasattr(self._env, name):
                setattr(self._env, name, value)
        self._env.set_instruction(instruction=self._instruction)
        self._seed = seed
        self._step_count = 0
        self._latest_raw_obs = self._env.get_obs()

        self._episode_num += 1
        logger.info("Episode %d: %s seed=%d", self._episode_num, self._task_name, seed)

    def get_observation(self, *, require_cameras: bool = True) -> Optional[Observation]:
        """Return the current multi-view observation (cameras are always rendered)."""
        if self._env is None:
            return None
        raw_obs = self._latest_raw_obs if self._latest_raw_obs is not None else self._env.get_obs()
        obs = ObservationWrapper.wrap(raw_obs, action_type=self.action_type)
        obs.instruction = self._instruction
        return obs

    def publish_action(self, action: Action) -> None:
        """Advance RoboTwin by one ``take_action`` step."""
        if self._env is None:
            raise RuntimeError("Call reset() before publish_action()")
        raw_action = ActionWrapper.unwrap(action, action_type=self.action_type)
        if raw_action.shape != (self.action_dim,):
            raise ValueError(
                f"RoboTwin {self.action_type} action must have shape ({self.action_dim},), "
                f"got {raw_action.shape}"
            )
        robotwin_type = "ee" if self.action_type == "eef" else "qpos"
        self._env.take_action(raw_action, action_type=robotwin_type)
        self._step_count += 1
        self._latest_raw_obs = self._env.get_obs()

    def is_episode_done(self) -> bool:
        if self._env is None:
            return True
        return bool(self._env.eval_success) or self._env.take_action_cnt >= self._env.step_lim

    def get_episode_result(self) -> Dict[str, Any]:
        return {
            "task": self._task_name,
            "episode": self._episode_num - 1,
            "success": bool(self._env.eval_success) if self._env is not None else False,
            "steps": int(self._env.take_action_cnt) if self._env is not None else 0,
            "seed": self._seed,
            "instruction": self._instruction,
        }

    def stop(self) -> None:
        if self._env is not None:
            env = self._env
            self._env = None
            self._close_env(env, "controller stop")
            env = None
            self._release_gpu_memory("controller stop")

    @staticmethod
    def _close_env(env, label: str) -> None:
        try:
            env.close_env()
        except Exception as exc:
            logger.warning("Failed to close %s env: %s", label, exc)

    @staticmethod
    def _release_gpu_memory(label: str) -> None:
        """Collect dead scene objects, empty PyTorch's CUDA cache and log usage."""
        # SAPIEN/curobo objects can sit in reference cycles; collect them before
        # empty_cache() or their tensors are still live and cannot be returned.
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info()
                logger.info(
                    "Released %s env: cuda_free=%.2f/%.2f GiB allocated=%.2f GiB reserved=%.2f GiB",
                    label, free / 2**30, total / 2**30,
                    torch.cuda.memory_allocated() / 2**30,
                    torch.cuda.memory_reserved() / 2**30,
                )
        except Exception as exc:
            logger.warning("Failed to release CUDA cache after %s: %s", label, exc)

    def _create_env(self):
        envs_module = importlib.import_module(f"envs.{self._task_name}")
        env_class = getattr(envs_module, self._task_name)
        return env_class()

    def _load_env_args(self) -> Dict[str, Any]:
        """Load the task config plus embodiment and camera settings (once)."""
        import yaml
        from envs import CONFIGS_PATH

        config_path = os.path.join(
            self._robotwin_dir, "task_config", f"{self._task_config_name}.yml")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"RoboTwin task_config not found: {config_path}")
        with open(config_path, "r") as f:
            args = yaml.safe_load(f)

        args["eval_mode"] = True
        args["render_freq"] = 0

        embodiment_type = args.get("embodiment", ["aloha-agilex"])
        with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r") as f:
            embodiment_types = yaml.safe_load(f)
        robot_file = embodiment_types[embodiment_type[0]]["file_path"]
        args["left_robot_file"] = robot_file
        args["right_robot_file"] = robot_file
        args["dual_arm_embodied"] = True

        with open(os.path.join(robot_file, "config.yml"), "r") as f:
            embodiment_config = yaml.safe_load(f)
        args["left_embodiment_config"] = embodiment_config
        args["right_embodiment_config"] = embodiment_config

        with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), "r") as f:
            camera_config = yaml.safe_load(f)
        head_cam = args["camera"]["head_camera_type"]
        args["head_camera_h"] = camera_config[head_cam]["h"]
        args["head_camera_w"] = camera_config[head_cam]["w"]
        return args

    def _generate_instruction(self, episode_info) -> str:
        """Pick an instruction from RoboTwin's generator, or a generic fallback."""
        try:
            from generate_episode_instructions import generate_episode_descriptions

            results = generate_episode_descriptions(self._task_name, [episode_info["info"]], 1)
            instructions = results[0][self._instruction_type]
        except Exception as exc:
            logger.warning("Instruction generation failed: %s", exc)
            return f"Perform the {self._task_name.replace('_', ' ')} task."

        if self._instruction_index is None:
            return str(np.random.choice(instructions))
        if self._instruction_index >= len(instructions):
            raise IndexError(
                f"instruction_index={self._instruction_index} is out of range "
                f"for {len(instructions)} {self._instruction_type!r} instructions"
            )
        return instructions[self._instruction_index]
