"""RoboCasa365 task sets, target-split subsets and per-subset result summaries.

Usage::

    # list TASK_SET_REGISTRY keys and sizes
    python -m controllers.simulation.robocasa365.task_sets --list
    # expand a task set (default: config.yaml task_set) as "TASK<TAB>name" lines
    python -m controllers.simulation.robocasa365.task_sets --print-tasks target50
    # print the per-subset table of a merged results file
    python -m controllers.simulation.robocasa365.task_sets --report results_merged.json

``subset_summary`` plugs into the generic merger::

    python -m controllers.simulation.common.results ... \
        --extra-summary controllers.simulation.robocasa365.task_sets:subset_summary
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional, Tuple

from utils.logging_utils import setup_logger

logger = setup_logger("RoboCasa365TaskSets")

# The three target-split subsets in report order. target50 is exactly their
# concatenation and they are pairwise disjoint, so grouping by them partitions a
# target50 run with nothing double-counted.
TARGET_SUBSETS = ("atomic_seen", "composite_seen", "composite_unseen")
OTHER_SUBSET = "other"


def config_dirs() -> Tuple[Optional[str], Optional[str]]:
    """Return (robocasa_dir, robosuite_dir) from config.yaml, None when unset."""
    from controllers import simulation
    from controllers.simulation.robocasa365.controller import optional_path

    cfg = simulation.get_config("robocasa365")
    return optional_path(cfg.get("robocasa365_dir")), optional_path(cfg.get("robosuite_dir"))


def _ensure(robocasa_dir: Optional[str], robosuite_dir: Optional[str]) -> None:
    from controllers.simulation.robocasa365.controller import ensure_robocasa365

    ensure_robocasa365(robocasa_dir, robosuite_dir)


def task_set_registry(robocasa_dir: Optional[str] = None,
                      robosuite_dir: Optional[str] = None) -> Dict[str, List[str]]:
    """Return robocasa's TASK_SET_REGISTRY as {name: [task, ...]}."""
    _ensure(robocasa_dir, robosuite_dir)
    from robocasa.utils.dataset_registry import TASK_SET_REGISTRY

    return {name: list(tasks) for name, tasks in TASK_SET_REGISTRY.items()}


def resolve_task_set(task_set: str, robocasa_dir: Optional[str] = None,
                     robosuite_dir: Optional[str] = None) -> List[str]:
    """Expand a TASK_SET_REGISTRY key (e.g. ``target50``) into task names."""
    registry = task_set_registry(robocasa_dir, robosuite_dir)
    if task_set not in registry:
        raise ValueError(f"unknown task_set {task_set!r}; available: {sorted(registry)}")
    return registry[task_set]


def task_subset_map(robocasa_dir: Optional[str] = None,
                    robosuite_dir: Optional[str] = None) -> Dict[str, str]:
    """Map each target-split task name to its subset key."""
    _ensure(robocasa_dir, robosuite_dir)
    from robocasa.utils.dataset_registry import TARGET_TASKS

    return {task: subset for subset in TARGET_SUBSETS for task in TARGET_TASKS[subset]}


def summarize_by_subset(task_results: Dict[str, dict],
                        robocasa_dir: Optional[str] = None,
                        robosuite_dir: Optional[str] = None,
                        *,
                        subset_map: Optional[Dict[str, str]] = None) -> Dict[str, dict]:
    """Group per-task results into the target-split subsets.

    Returns ``{subset: {"success_rate", "successes", "total", "num_tasks",
    "tasks"}}`` in TARGET_SUBSETS order, holding only subsets with results.
    Tasks outside the target split land under ``"other"`` so nothing is
    dropped. ``success_rate`` is the unweighted mean over the subset's tasks
    (like the headline ``avg_success_rate``); ``successes``/``total`` are
    episode sums.
    """
    subset_of = subset_map if subset_map is not None else task_subset_map(
        robocasa_dir, robosuite_dir,
    )
    grouped: Dict[str, List[str]] = {}
    for task in sorted(task_results):
        grouped.setdefault(subset_of.get(task, OTHER_SUBSET), []).append(task)

    summary: Dict[str, dict] = {}
    for subset in (*TARGET_SUBSETS, OTHER_SUBSET):
        tasks = grouped.get(subset)
        if not tasks:
            continue
        rates = [float(task_results[t]["success_rate"]) for t in tasks]
        summary[subset] = {
            "success_rate": sum(rates) / len(rates),
            "successes": sum(int(task_results[t].get("successes", 0)) for t in tasks),
            "total": sum(int(task_results[t].get("total", 0)) for t in tasks),
            "num_tasks": len(tasks),
            "tasks": tasks,
        }
    return summary


def subset_summary(tasks: Dict[str, dict]) -> Dict[str, Any]:
    """``--extra-summary`` hook: add ``by_subset`` to a merged results file.

    Needs robocasa importable (run the merge with the simulator interpreter).
    If it is not, or the registry lookup fails in any other way, the merge
    still succeeds and records ``by_subset_error``.
    """
    try:
        return {"by_subset": summarize_by_subset(tasks, *config_dirs())}
    except Exception as exc:  # never fail the merge over the optional breakdown
        logger.warning("Per-subset summary unavailable: %s", exc)
        return {"by_subset": None, "by_subset_error": f"{type(exc).__name__}: {exc}"}


def format_report(merged: Dict[str, Any]) -> str:
    """Render the per-subset and per-task table of a merged results dict."""
    tasks = merged.get("tasks") or {}
    by_subset = merged.get("by_subset") or {}
    lines = [f"avg_success_rate {100 * float(merged.get('avg_success_rate', 0.0)):5.1f}%"
             f"  ({len(tasks)} tasks, complete={merged.get('complete')})"]
    for subset, s in by_subset.items():
        lines.append(
            f"  {subset:20s} {100 * s['success_rate']:5.1f}%  "
            f"{s['successes']:4d}/{s['total']:4d} episodes  ({s['num_tasks']} tasks)"
        )
    groups = {k: v["tasks"] for k, v in by_subset.items()} or {"tasks": sorted(tasks)}
    for subset, names in groups.items():
        lines.append(f"[{subset}]")
        for name in names:
            r = tasks.get(name, {})
            lines.append(
                f"  {name:36s} {int(r.get('successes', 0)):3d}/{int(r.get('total', 0)):3d} "
                f"({100 * float(r.get('success_rate', 0.0)):.0f}%)"
            )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RoboCasa365 task-set helper.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="List task sets and their sizes.")
    mode.add_argument("--print-tasks", nargs="?", const="", metavar="TASK_SET",
                      help="Print TASK<TAB>name lines (default: config.yaml task_set).")
    mode.add_argument("--report", metavar="MERGED_JSON",
                      help="Print the per-subset table of a merged results file.")
    args = parser.parse_args(argv)

    if args.report:
        with open(args.report) as f:
            print(format_report(json.load(f)))
        return 0

    robocasa_dir, robosuite_dir = config_dirs()
    if args.list:
        for name, tasks in task_set_registry(robocasa_dir, robosuite_dir).items():
            print(f"{name:32s} {len(tasks):4d} tasks")
        return 0

    task_set = args.print_tasks
    if not task_set:
        from controllers import simulation

        task_set = simulation.get_config("robocasa365").get("task_set") or "target50"
    # Library imports may print to stdout; the TASK<TAB> prefix lets callers
    # keep only real task names.
    for task in resolve_task_set(task_set, robocasa_dir, robosuite_dir):
        print(f"TASK\t{task}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
