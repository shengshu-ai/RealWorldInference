"""Closed-loop simulator evaluation worker.

Pops tasks from a shared queue, runs episodes against a policy served by
``python -m policy.serve_policy`` (direct WebSocket protocol) and writes
``<output>/results.json`` after every task.

Usage::

    python -m controllers.simulation.common.worker \
        --sim robotwin --policy-url ws://127.0.0.1:8765 \
        --queue run/task_queue.txt --num-episodes 50 --output run/worker0 \
        [--set action_type=eef --set task_config=demo_clean] [--save-video]
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Dict, List, Optional

import yaml

from controllers import simulation
from controllers.simulation.common.executor import ActionContractError, SimExecutor
from controllers.simulation.common.policy_client import PolicyError, SyncPolicyClient
from controllers.simulation.controller import SimulatorEnvironmentError
from controllers.simulation.common.recorder import EpisodeRecorder, episode_video_path
from controllers.simulation.common.results import summarize, write_json_atomic
from controllers.simulation.common.task_queue import pop_task
from utils.logging_utils import setup_logger

logger = setup_logger("SimWorker")

# Exit status of a worker that stopped early; run_eval.sh treats any non-zero
# status as a failed worker.
EXIT_ABORTED = 3

# Errors after which every remaining episode would fail the same way.
_FATAL_ERRORS = (ActionContractError, SimulatorEnvironmentError)


class WorkerAborted(RuntimeError):
    """The worker stopped before draining the queue; results.json says why."""


def _is_policy_error(exc: BaseException) -> bool:
    """True for failures of the policy server or the connection to it."""
    if isinstance(exc, (PolicyError, ConnectionError, TimeoutError)):
        return True
    return type(exc).__module__.startswith("websockets")


def run_episode(
    controller,
    policy: SyncPolicyClient,
    executor: SimExecutor,
    recorder: EpisodeRecorder,
    *,
    max_chunks: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one already-reset episode to completion and return its result."""
    executor.reset()
    recorder.reset()
    first = controller.get_observation(require_cameras=True)
    if first is None:
        raise RuntimeError("controller returned no observation after reset")
    wire_config = policy.connect(instruction=first.instruction or "")
    executor.apply_wire_config(wire_config)
    recorder.add_obs(first)

    obs = first
    chunks = 0
    try:
        while not controller.is_episode_done():
            if max_chunks is not None and chunks >= max_chunks:
                logger.warning("Stopping episode after max_chunks=%d", max_chunks)
                break
            if obs is None:
                obs = controller.get_observation(require_cameras=True)
                if obs is None:
                    raise RuntimeError("controller returned no observation")
            action = policy.infer(executor.prepare_obs(obs))
            if executor.execute(action) == 0:
                break
            chunks += 1
            obs = None
    finally:
        policy.close()
    result = dict(controller.get_episode_result())
    result["chunks"] = chunks
    return result


def run_worker(
    sim: str,
    policy_url: str,
    queue_file: str,
    output_dir: str,
    *,
    num_episodes: int,
    overrides: Optional[Dict[str, Any]] = None,
    lock_file: Optional[str] = None,
    save_video: bool = False,
    video_fps: int = 30,
    max_chunks: Optional[int] = None,
    inference_timeout: float = 600.0,
    max_consecutive_policy_errors: int = 3,
    max_consecutive_errors: int = 10,
) -> Dict[str, Any]:
    """Drain the task queue; raise WorkerAborted when it has to stop early.

    Episodes that fail are recorded as errors and the worker moves on, except
    that it stops (after writing results.json) when:

    * the policy's actions do not fit the simulator (``ActionContractError``)
      or the simulator reports a broken installation
      (``SimulatorEnvironmentError``): later episodes would fail identically;
    * ``max_consecutive_policy_errors`` episodes in a row fail because the
      policy server is unreachable, times out or raises;
    * ``max_consecutive_errors`` episodes in a row fail for any reason.

    A limit of 0 disables that check. Tasks still queued stay in the queue for
    other workers; the merged results then report them as missing.
    """
    controller = simulation.get_controller(sim, **(overrides or {}))
    executor_cfg = controller.config.get("executor") or {}
    executor = SimExecutor(
        controller,
        action_dim=getattr(controller, "action_dim", None),
        observation=executor_cfg.get("observation"),
    )
    recorder = EpisodeRecorder(enabled=save_video, fps=video_fps)
    if save_video:
        executor.on_action_step = recorder.add_obs
    policy = SyncPolicyClient(policy_url, inference_timeout=inference_timeout)

    results_path = f"{output_dir}/results.json"
    all_tasks: Dict[str, Dict[str, Any]] = {}
    aborted: Optional[str] = None
    error_streak = 0
    policy_error_streak = 0

    def write_results() -> None:
        payload = {"sim": sim, **summarize(all_tasks), "tasks": all_tasks}
        if aborted:
            payload["aborted"] = aborted
        write_json_atomic(results_path, payload)

    def record_task(task: str, episodes: List[Dict[str, Any]], started: float) -> None:
        successes = sum(e["success"] for e in episodes)
        all_tasks[task] = {
            "success_rate": successes / max(num_episodes, 1),
            "successes": successes,
            "total": len(episodes),
            "errors": sum(1 for e in episodes if "error" in e),
            "time": round(time.time() - started, 1),
            "episodes": episodes,
        }

    controller.start()
    try:
        while aborted is None:
            task = pop_task(queue_file, lock_file)
            if not task:
                logger.info("Queue empty, worker exiting")
                break
            logger.info("Task %s (%d episodes)", task, num_episodes)
            controller.set_task(task)
            task_start = time.time()
            episodes: List[Dict[str, Any]] = []
            for ep in range(num_episodes):
                ep_start = time.time()
                try:
                    controller.reset()
                    result = run_episode(
                        controller, policy, executor, recorder, max_chunks=max_chunks,
                    )
                except Exception as exc:
                    logger.exception("%s ep%d failed", task, ep)
                    error = f"{type(exc).__name__}: {exc}"
                    result = {"task": task, "episode": ep, "success": False,
                              "steps": 0, "error": error}
                    error_streak += 1
                    policy_error_streak = policy_error_streak + 1 if _is_policy_error(exc) else 0
                    if isinstance(exc, _FATAL_ERRORS):
                        aborted = f"fatal error: {error}"
                    elif (max_consecutive_policy_errors
                          and policy_error_streak >= max_consecutive_policy_errors):
                        aborted = (f"{policy_error_streak} consecutive policy/connection "
                                   f"errors, last: {error}")
                    elif max_consecutive_errors and error_streak >= max_consecutive_errors:
                        aborted = f"{error_streak} consecutive episode errors, last: {error}"
                else:
                    error_streak = 0
                    policy_error_streak = 0
                result["episode"] = ep
                result["success"] = bool(result.get("success", False))
                result["time"] = round(time.time() - ep_start, 1)
                episodes.append(result)
                recorder.save(episode_video_path(output_dir, task, ep, result["success"]))
                successes = sum(e["success"] for e in episodes)
                logger.info(
                    "%s ep%d: %s steps=%s %.1fs SR=%d/%d",
                    task, ep, "success" if result["success"] else "fail",
                    result.get("steps"), result["time"], successes, ep + 1,
                )
                if aborted:
                    break

            record_task(task, episodes, task_start)
            logger.info(">>> %s: SR=%d/%d", task, all_tasks[task]["successes"], num_episodes)
            write_results()
    finally:
        policy.close()
        controller.stop()
    if aborted:
        write_results()
        logger.error("Worker stopped early: %s", aborted)
        raise WorkerAborted(aborted)
    if not all_tasks:
        write_results()
    return all_tasks


def parse_overrides(items: List[str]) -> Dict[str, Any]:
    """Parse ``key=value`` pairs; values are YAML so numbers/bools/lists work."""
    overrides: Dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set expects key=value, got {item!r}")
        overrides[key] = yaml.safe_load(value)
    return overrides


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sim", required=True, choices=simulation.available())
    parser.add_argument("--policy-url", required=True, help="ws://host:port of a policy server, e.g. python -m policy.serve_policy")
    parser.add_argument("--queue", required=True, help="Task queue file (one task per line).")
    parser.add_argument("--lock", default=None, help="Lock file (default: <queue>.lock).")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--output", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="Override a config.yaml field.")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="Safety cap on policy requests per episode.")
    parser.add_argument("--inference-timeout", type=float, default=600.0)
    parser.add_argument("--max-consecutive-policy-errors", type=int, default=3,
                        help="Stop after this many episodes in a row fail because of the "
                             "policy server (0 disables).")
    parser.add_argument("--max-consecutive-errors", type=int, default=10,
                        help="Stop after this many episodes in a row fail for any reason "
                             "(0 disables).")
    args = parser.parse_args(argv)
    if args.num_episodes < 1:
        parser.error("--num-episodes must be >= 1")

    try:
        run_worker(
            args.sim, args.policy_url, args.queue, args.output,
            num_episodes=args.num_episodes,
            overrides=parse_overrides(args.overrides),
            lock_file=args.lock,
            save_video=args.save_video,
            video_fps=args.video_fps,
            max_chunks=args.max_chunks,
            inference_timeout=args.inference_timeout,
            max_consecutive_policy_errors=args.max_consecutive_policy_errors,
            max_consecutive_errors=args.max_consecutive_errors,
        )
    except WorkerAborted:
        sys.exit(EXIT_ABORTED)


if __name__ == "__main__":
    main()
