"""Merge RoboDojo's official ``_result.json`` files into run summaries.

Usage::

    python -m controllers.simulation.robodojo.results --bench-dir RUN_DIR
    python -m controllers.simulation.robodojo.results \
        --validate-result path/_result.json --expected-episodes 50

``RUN_DIR/official_results.jsonl`` (written by ``run_eval.sh``) holds one JSON
record per task/seed attempt; the last record for a ``(task, seed)`` wins.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_manifest(path: Path) -> List[Dict[str, Any]]:
    records: Dict[tuple, Dict[str, Any]] = {}
    if not path.is_file():
        return []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        records[(record["task"], int(record["seed"]))] = record
    return list(records.values())


def _load_official(record: Dict[str, Any]) -> Dict[str, Any]:
    result_path = Path(record["result_path"])
    merged = dict(record)
    merged["official_result"] = str(result_path)
    merged["successes"] = 0
    merged["total"] = 0
    merged["success_rate"] = 0.0
    merged["average_score"] = 0.0

    if record.get("status") == "dry_run":
        merged["failure_reason"] = None
        return merged
    if not result_path.is_file():
        merged["status"] = "failed"
        merged["failure_reason"] = record.get("failure_reason") or "missing official _result.json"
        return merged

    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        merged["status"] = "failed"
        merged["failure_reason"] = f"invalid official result: {exc}"
        return merged

    details = payload.get("details")
    detail_rows = list(details.values()) if isinstance(details, dict) else []
    total = int(payload.get("eval_time", len(detail_rows)) or 0)
    successes = sum(
        1 for detail in detail_rows if isinstance(detail, dict) and detail.get("success") is True
    )
    if not detail_rows and total:
        successes = round(float(payload.get("success_rate", 0.0)) * total)

    merged["official_payload"] = payload
    merged["successes"] = successes
    merged["total"] = total
    merged["success_rate"] = successes / total if total else 0.0
    merged["average_score"] = float(payload.get("score", 0.0) or 0.0)
    if int(record.get("exit_code", 0)) != 0:
        merged["status"] = "failed"
        merged["failure_reason"] = (
            record.get("failure_reason") or f"client exited with {record['exit_code']}"
        )
    elif total <= 0:
        merged["status"] = "failed"
        merged["failure_reason"] = "official result contains no episodes"
    elif total != int(record["episodes"]):
        merged["status"] = "failed"
        merged["failure_reason"] = (
            "official result episode count does not match request: "
            f"expected {record['episodes']}, got {total}"
        )
    else:
        merged["status"] = "completed"
        merged["failure_reason"] = None
    return merged


def validate_official_result(result_path: Path, expected_episodes: int) -> Optional[str]:
    """Return a failure reason when one official result is incomplete, else None."""
    record = _load_official({
        "result_path": str(result_path),
        "episodes": expected_episodes,
        "status": "completed",
        "exit_code": 0,
    })
    return record.get("failure_reason")


def _group_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    successes = sum(record["successes"] for record in records)
    total = sum(record["total"] for record in records)
    score_total = sum(record["average_score"] * record["total"] for record in records)
    return {
        "successes": successes,
        "total": total,
        "success_rate": successes / total if total else 0.0,
        "average_score": score_total / total if total else 0.0,
    }


def _grouped(records: List[Dict[str, Any]], field: str) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        value = record.get(field)
        if value is None and field == "canonical_task":
            value = record.get("task")
        groups[str(value if value is not None else "unknown")].append(record)
    return {name: _group_stats(group) for name, group in sorted(groups.items())}


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate loaded records; the headline rate is the mean over dimensions."""
    successes = sum(record["successes"] for record in records)
    total = sum(record["total"] for record in records)
    failed_items = []
    for record in records:
        failed_episodes = record["total"] - record["successes"]
        if record["status"] == "failed" or failed_episodes:
            failed_items.append({
                "task": record["task"],
                "canonical_task": record.get("canonical_task", record["task"]),
                "variant": record.get("variant", "standard"),
                "seed": record["seed"],
                "dimension": record.get("dimension"),
                "worker": record.get("worker"),
                "status": record["status"],
                "failed_episodes": failed_episodes,
                "total_episodes": record["total"],
                "reason": record.get("failure_reason"),
                "official_result": record["official_result"],
                "log": record.get("log_path"),
            })

    by_dimension = _grouped(records, "dimension")
    official_dimensions = [
        stats for name, stats in by_dimension.items()
        if name != "unknown" and stats["total"] > 0
    ]
    count = len(official_dimensions)
    return {
        "successes": successes,
        "total_episodes": total,
        "success_rate": (
            sum(s["success_rate"] for s in official_dimensions) / count if count else 0.0
        ),
        "average_score": (
            sum(s["average_score"] for s in official_dimensions) / count if count else 0.0
        ),
        "episode_weighted_success_rate": successes / total if total else 0.0,
        "num_items": len(records),
        "num_completed_items": sum(r["status"] == "completed" for r in records),
        "num_failed_items": sum(r["status"] == "failed" for r in records),
        "num_dry_run_items": sum(r["status"] == "dry_run" for r in records),
        "by_dimension": by_dimension,
        "by_task": _grouped(records, "canonical_task"),
        "by_seed": _grouped(records, "seed"),
        "failures": failed_items,
        "items": records,
    }


def merge(bench_dir: Path, manifest: Optional[Path] = None) -> Dict[str, Any]:
    """Write ``results_merged.json`` under ``bench_dir`` and return the summary."""
    manifest = manifest or bench_dir / "official_results.jsonl"
    records = [_load_official(record) for record in _read_manifest(manifest)]
    summary = summarize(records)
    summary["manifest"] = str(manifest)
    summary["official_result_paths"] = [
        record["official_result"] for record in records
        if Path(record["official_result"]).is_file()
    ]
    (bench_dir / "results_merged.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--validate-result", type=Path)
    parser.add_argument("--expected-episodes", type=int)
    args = parser.parse_args(argv)
    if args.validate_result is not None:
        if args.expected_episodes is None:
            parser.error("--validate-result requires --expected-episodes")
        reason = validate_official_result(args.validate_result, args.expected_episodes)
        if reason is not None:
            print(reason)
            return 1
        return 0
    if args.bench_dir is None:
        parser.error("--bench-dir is required unless --validate-result is used")
    summary = merge(args.bench_dir, args.manifest)
    print(
        f"RoboDojo: {summary['successes']}/{summary['total_episodes']} "
        f"(official success rate {summary['success_rate'] * 100:.1f}%, "
        f"average score {summary['average_score']:.2f}), "
        f"failed items: {summary['num_failed_items']}"
    )
    return 1 if summary["num_failed_items"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
