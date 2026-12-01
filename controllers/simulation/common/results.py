"""Per-worker result files and multi-worker merging.

Usage::

    python -m controllers.simulation.common.results \
        --expected-tasks task_list.txt --num-episodes 50 \
        --output results_merged.json run_dir/worker*/results.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional


def write_json_atomic(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def summarize(tasks: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Average task success rates and count episodes."""
    rates = [t["success_rate"] for t in tasks.values()]
    return {
        "avg_success_rate": (sum(rates) / len(rates)) if rates else 0.0,
        "num_tasks": len(tasks),
        "successes": sum(int(t.get("successes", 0)) for t in tasks.values()),
        "episodes": sum(int(t.get("total", 0)) for t in tasks.values()),
    }


def merge_results(
    result_files: Iterable[str],
    expected_tasks: Optional[List[str]] = None,
    num_episodes: Optional[int] = None,
    extra_summary: Optional[Callable[[Dict[str, Dict[str, Any]]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    tasks: Dict[str, Dict[str, Any]] = {}
    duplicates: List[str] = []
    aborted: Dict[str, str] = {}
    for path in result_files:
        with open(path) as f:
            data = json.load(f)
        if data.get("aborted"):
            aborted[path] = data["aborted"]
        for name, result in (data.get("tasks") or {}).items():
            if name in tasks:
                duplicates.append(name)
            tasks[name] = result

    merged: Dict[str, Any] = {**summarize(tasks), "tasks": dict(sorted(tasks.items()))}
    problems: List[str] = []
    if aborted:
        merged["aborted_workers"] = aborted
        problems.append(f"{len(aborted)} workers stopped early")
    if duplicates:
        merged["duplicate_tasks"] = sorted(set(duplicates))
        problems.append("duplicate tasks")
    if expected_tasks is not None:
        missing = sorted(set(expected_tasks) - set(tasks))
        unexpected = sorted(set(tasks) - set(expected_tasks))
        merged["missing_tasks"] = missing
        merged["unexpected_tasks"] = unexpected
        if missing:
            problems.append(f"{len(missing)} missing tasks")
        if unexpected:
            problems.append(f"{len(unexpected)} unexpected tasks")
    if num_episodes is not None:
        short = sorted(n for n, t in tasks.items() if int(t.get("total", 0)) != num_episodes)
        merged["wrong_episode_count"] = short
        if short:
            problems.append(f"{len(short)} tasks with episode count != {num_episodes}")
    errored = {n: int(t.get("errors", 0)) for n, t in tasks.items() if int(t.get("errors", 0))}
    merged["errored_episodes"] = sum(errored.values())
    if errored:
        # An episode that raised (simulator/renderer/policy failure) is not a
        # policy failure; a run containing them must not look complete.
        merged["errored_tasks"] = dict(sorted(errored.items()))
        problems.append(f"{merged['errored_episodes']} episodes raised errors")
    if extra_summary is not None:
        merged.update(extra_summary(tasks))
    merged["complete"] = not problems
    merged["problems"] = problems
    return merged


def _load_callable(spec: str) -> Callable:
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"--extra-summary must look like module:function, got {spec!r}")
    return getattr(importlib.import_module(module_name), attr)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Merge simulator worker results.")
    parser.add_argument("result_files", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-tasks", help="File with one expected task per line.")
    parser.add_argument("--num-episodes", type=int)
    parser.add_argument("--extra-summary", help="module:function returning extra summary keys.")
    args = parser.parse_args(argv)

    expected = None
    if args.expected_tasks:
        with open(args.expected_tasks) as f:
            expected = [line.strip() for line in f if line.strip()]
    extra = _load_callable(args.extra_summary) if args.extra_summary else None
    files = [p for p in args.result_files if os.path.isfile(p)]
    merged = merge_results(files, expected, args.num_episodes, extra)
    write_json_atomic(args.output, merged)
    print(
        f"avg_success_rate={merged['avg_success_rate']:.4f} tasks={merged['num_tasks']} "
        f"complete={merged['complete']} problems={merged['problems']}"
    )
    return 0 if merged["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
