"""RoboCasa365 (robocasa 1.0.1) kitchen simulator as a SimulationRobot.

Envs are built through ``robocasa.utils.env_utils.create_env(split=...)`` so the
split -> (object instances, kitchen scenes) mapping follows the upstream eval
protocol: ``target`` = target objects + the held-out scenes, ``pretrain`` =
pretrain objects + the large scene pool.

Per-task horizons come from the robocasa registry (``get_task_horizon``);
``max_steps`` is only the fallback for tasks without one.

The env is built once per task and reused across episodes: robosuite's
``reset()`` already rebuilds the sim on hard reset and draws a fresh
layout/style from the env rng. ``rebuild_env_each_episode: true`` restores the
slower rebuild-per-episode behaviour.

robocasa and robosuite are imported lazily so this module (and the simulation
registry) can be imported without the simulator installed.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional

import numpy as np

from controllers.simulation.controller import SimulationRobot
from utils.logging_utils import setup_logger
from utils.message import Action, Observation

from .data_wrapper import (
    ACTION_LAYOUTS,
    ARIO_ACTION_DIM,
    CAMERA_NAMES,
    PROPRIO_KEYS,
    VIEW_MAP,
    ActionWrapper,
    ObservationWrapper,
)
from .egl import robosuite_egl_device_ids, set_egl_device

logger = setup_logger("RoboCasa365Controller")

SPLITS = ("pretrain", "target", "all")
INSTALL_HINT = (
    "RoboCasa365 needs robocasa 1.0.1 and robosuite 1.5.2 (master) installed in the "
    "simulator environment, or ROBOCASA365_DIR / ROBOCASA365_ROBOSUITE_DIR pointing at "
    "the checkouts; see controllers/simulation/robocasa365/README.md"
)

# Defaults mirror config.yaml so a partial config behaves like the shipped one.
DEFAULTS: Dict[str, Any] = {
    "robots": "PandaOmron",
    "split": "pretrain",
    "task_set": "target50",
    "camera_height": 256,
    "camera_width": 256,
    "flip_images": True,
    "randomize_cameras": False,
    "proprio": "base_relative",
    "max_steps": 500,
    "num_steps_wait": 10,
    "action_layout": "ario_groot",
    "base_and_mode_action": [0.0, 0.0, 0.0, 0.0, -1.0],
    "deterministic": True,
    "seed": 195,
    "rebuild_env_each_episode": False,
}

_import_done = False


def optional_path(value: Any) -> Optional[str]:
    """Return a configured checkout path, or None when unset/unexpanded."""
    if value is None:
        return None
    path = str(value).strip()
    if not path or "$" in path:
        # "${ROBOCASA365_DIR}" stays literal when the variable is unset.
        return None
    if not os.path.isdir(path):
        raise ValueError(f"RoboCasa365 checkout path does not exist: {path!r}")
    return path


def ensure_robocasa365(robocasa_dir: Optional[str] = None,
                       robosuite_dir: Optional[str] = None) -> None:
    """Import robocasa (which registers the kitchen envs with robosuite) once.

    Configured checkouts are put ahead of anything installed in the
    environment. MUJOCO_EGL_DEVICE_ID is switched to the physical GPU id for the
    import-time check and back to the logical ordinal afterwards.
    """
    global _import_done
    if _import_done:
        return
    for path in (robosuite_dir, robocasa_dir):
        if path and path not in sys.path:
            sys.path.insert(0, path)

    original_egl_device = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    import_egl_device, runtime_egl_device = robosuite_egl_device_ids()
    set_egl_device(import_egl_device)
    try:
        try:
            import robocasa  # noqa: F401
            from robocasa.utils import dataset_registry
        except ImportError as exc:
            raise ImportError(f"{INSTALL_HINT} ({exc})") from exc

        # A v0.2 checkout has a different registry; fail here rather than with
        # confusing downstream errors.
        if not hasattr(dataset_registry, "ATOMIC_TASK_DATASETS"):
            raise RuntimeError(
                f"robocasa at {robocasa_dir or 'site-packages'!r} has no "
                "ATOMIC_TASK_DATASETS; this looks like robocasa v0.2. RoboCasa365 "
                "needs robocasa 1.0.1."
            )
    except Exception:
        set_egl_device(original_egl_device)
        raise

    set_egl_device(runtime_egl_device)
    _import_done = True


class RoboCasa365Robot(SimulationRobot):
    """RoboCasa365 MuJoCo kitchen env; one ``publish_action`` = one env step."""

    def __init__(self, config: Dict[str, Any], in_collect: bool = False):
        config = {**DEFAULTS, **dict(config)}
        config.setdefault("action_type", "eef")
        super().__init__(config, in_collect)

        self._robocasa_dir = optional_path(config.get("robocasa365_dir"))
        self._robosuite_dir = optional_path(config.get("robosuite_dir"))
        self._robots = config["robots"]
        self._split = config["split"]
        if self._split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self._split!r}")
        self._cam_h = int(config["camera_height"])
        self._cam_w = int(config["camera_width"])
        if self._cam_h <= 0 or self._cam_w <= 0:
            raise ValueError(
                f"camera_height/camera_width must be positive, got {self._cam_h}x{self._cam_w}"
            )
        self._flip_images = bool(config["flip_images"])
        self._randomize_cameras = bool(config["randomize_cameras"])
        self._proprio = config["proprio"]
        if self._proprio not in PROPRIO_KEYS:
            raise ValueError(
                f"proprio must be one of {sorted(PROPRIO_KEYS)}, got {self._proprio!r}"
            )
        self._max_steps_default = int(config["max_steps"])
        if self._max_steps_default <= 0:
            raise ValueError(f"max_steps must be positive, got {self._max_steps_default}")
        self._num_steps_wait = int(config["num_steps_wait"])
        if self._num_steps_wait < 0:
            raise ValueError(f"num_steps_wait must be >= 0, got {self._num_steps_wait}")
        self._action_layout = config["action_layout"]
        if self._action_layout not in ACTION_LAYOUTS:
            raise ValueError(
                f"action_layout must be one of {ACTION_LAYOUTS}, got {self._action_layout!r}"
            )
        self._base_and_mode_action = np.asarray(
            config["base_and_mode_action"], dtype=np.float32,
        ).reshape(-1)
        if self._base_and_mode_action.shape[0] != 5:
            raise ValueError(
                "base_and_mode_action must have 5 values [base_motion(4), control_mode(1)], "
                f"got {self._base_and_mode_action.shape[0]}"
            )
        self._deterministic = bool(config["deterministic"])
        self._base_seed = int(config["seed"])
        self._rebuild_each_episode = bool(config["rebuild_env_each_episode"])

        # Per-row dimension checked by the simulation executor. The "env" layout
        # accepts either the full 12-dim env action or a 7-dim arm action, so it
        # is validated in ActionWrapper instead.
        self.action_dim: Optional[int] = (
            ARIO_ACTION_DIM if self._action_layout == "ario_groot" else None
        )

        self._env = None
        self._task_name: Optional[str] = None
        self._episode_idx = 0
        self._step_count = 0
        self._max_steps = self._max_steps_default
        self._success = False
        self._instruction: Optional[str] = None
        self._latest_raw_obs: Optional[dict] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        # Fail before the worker pops a task when the simulator is missing.
        ensure_robocasa365(self._robocasa_dir, self._robosuite_dir)

    def stop(self) -> None:
        self._close_env()

    # ------------------------------------------------------------------
    # Task / episode control
    # ------------------------------------------------------------------

    def set_task(self, task_name: str) -> None:
        """Select a robocasa task name, e.g. ``CloseFridge`` or ``MixCakeFrosting``."""
        if not task_name:
            raise ValueError("task_name must be a non-empty robocasa task name")
        ensure_robocasa365(self._robocasa_dir, self._robosuite_dir)
        self._close_env()
        self._task_name = task_name
        self._episode_idx = 0
        self._max_steps = self._resolve_horizon(task_name)
        logger.info("Task %s split=%s max_steps=%d", task_name, self._split, self._max_steps)

    def reset(self) -> None:
        """Start a fresh episode, settle physics and fetch the first observation."""
        if self._task_name is None:
            raise RuntimeError("Call set_task() before reset()")
        if self._env is None or self._rebuild_each_episode:
            self._close_env()
            self._env = self._make_env()

        self._env.reset()
        zero_action = np.zeros(int(self._env.action_dim), dtype=np.float32)
        raw_obs = None
        for _ in range(self._num_steps_wait):
            raw_obs, _, _, _ = self._env.step(zero_action)
        if raw_obs is None:
            # num_steps_wait == 0: read observations without advancing the sim.
            raw_obs = self._env._get_observations(force_update=True)

        # The task-conditioned instruction is only valid after reset.
        try:
            self._instruction = self._env.get_ep_meta().get("lang") or None
        except Exception as exc:
            logger.warning("get_ep_meta failed: %s", exc)
            self._instruction = None

        self._step_count = 0
        self._success = False
        self._latest_raw_obs = raw_obs
        self._episode_idx += 1
        logger.info(
            "Episode %d: task=%s layout=%s style=%s instruction=%r",
            self._episode_idx, self._task_name,
            getattr(self._env, "layout_id", None), getattr(self._env, "style_id", None),
            self._instruction,
        )

    def is_episode_done(self) -> bool:
        if self._env is None:
            return True
        return self._success or self._step_count >= self._max_steps

    def get_episode_result(self) -> Dict[str, Any]:
        return {
            "task": self._task_name,
            "episode": self._episode_idx - 1,
            "success": bool(self._success),
            "steps": int(self._step_count),
            "horizon": int(self._max_steps),
            "split": self._split,
            "instruction": self._instruction,
        }

    # ------------------------------------------------------------------
    # Observation / action
    # ------------------------------------------------------------------

    def get_observation(self, *, require_cameras: bool = True) -> Optional[Observation]:
        if self._env is None or self._latest_raw_obs is None:
            return None
        if require_cameras:
            missing = [k for k in VIEW_MAP if k not in self._latest_raw_obs]
            if missing:
                logger.warning("Observation is missing camera images %s", missing)
                return None
        obs = ObservationWrapper.wrap(
            self._latest_raw_obs, flip_images=self._flip_images, proprio=self._proprio,
        )
        obs.instruction = self._instruction
        return obs

    def publish_action(self, action: Action) -> None:
        """Advance the simulator by exactly one control step."""
        if self._env is None:
            raise RuntimeError("Call set_task() and reset() before publish_action()")
        vec_factory = (
            self._env.robots[0].create_action_vector
            if self._action_layout == "ario_groot" else None
        )
        raw_action = ActionWrapper.unwrap(
            action,
            env_action_dim=int(self._env.action_dim),
            base_and_mode_action=self._base_and_mode_action,
            action_layout=self._action_layout,
            vec_factory=vec_factory,
        )
        raw_obs, _reward, _done, _info = self._env.step(raw_action)
        self._latest_raw_obs = raw_obs
        self._step_count += 1

        # Latched: the benchmark scores whether the task was ever achieved.
        try:
            if self._env._check_success():
                self._success = True
        except Exception as exc:
            logger.warning("_check_success failed: %s", exc)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _resolve_horizon(self, task_name: str) -> int:
        """Per-task horizon from the registry, falling back to ``max_steps``."""
        try:
            from robocasa.utils.dataset_registry_utils import get_task_horizon

            return int(get_task_horizon(task_name))
        except Exception as exc:
            logger.warning(
                "No registry horizon for %s (%s); using max_steps=%d",
                task_name, exc, self._max_steps_default,
            )
            return self._max_steps_default

    def _make_env(self):
        """Build the env for the current task via robocasa's ``create_env``."""
        ensure_robocasa365(self._robocasa_dir, self._robosuite_dir)
        try:
            from robocasa.utils.env_utils import create_env
        except ImportError as exc:
            raise ImportError(f"{INSTALL_HINT} ({exc})") from exc

        # One seed per task: robosuite seeds its rng at construction and each
        # reset() draws the next layout/style, giving a deterministic sequence.
        seed = self._base_seed if self._deterministic else None
        env = create_env(
            env_name=self._task_name,
            robots=self._robots,
            camera_names=list(CAMERA_NAMES),
            camera_widths=self._cam_w,
            camera_heights=self._cam_h,
            seed=seed,
            split=self._split,
            randomize_cameras=self._randomize_cameras,
            translucent_robot=False,
        )
        logger.info(
            "Built env task=%s split=%s seed=%s",
            self._task_name, self._split, seed,
        )
        return env

    def _close_env(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception as exc:
                logger.warning("env.close() failed: %s", exc)
            self._env = None
