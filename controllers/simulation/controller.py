"""Episodic simulator controller contract."""

from __future__ import annotations

from typing import Any, Dict

from controllers.base import BaseRobot


class SimulatorEnvironmentError(RuntimeError):
    """The simulator installation or host is broken; retrying episodes cannot help.

    Raise it for failures that repeat identically regardless of task or seed
    (missing renderer, missing assets, broken dependencies). The evaluation
    worker stops at once instead of recording every remaining episode as an
    error.
    """


class SimulationRobot(BaseRobot):
    """A simulator exposed through the controller contract plus episode control.

    Lifecycle used by ``controllers.simulation.common.worker``::

        robot.start()
        robot.set_task(task)
        for each episode:
            robot.reset()
            while not robot.is_episode_done():
                obs = robot.get_observation()
                ...one publish_action() per action row...
            robot.get_episode_result()
        robot.stop()

    ``publish_action`` advances the simulator by exactly one control step, so
    simulators run as fast as they can instead of following wall-clock time.
    """

    def set_task(self, task_name: str) -> None:
        """Select the task used by subsequent ``reset`` calls."""
        raise NotImplementedError

    def reset(self) -> None:
        """Start a new episode of the current task."""
        raise NotImplementedError

    def is_episode_done(self) -> bool:
        """Return True once the episode succeeded or hit its horizon."""
        raise NotImplementedError

    def get_episode_result(self) -> Dict[str, Any]:
        """Return at least ``{"task", "episode", "success", "steps"}``."""
        raise NotImplementedError
