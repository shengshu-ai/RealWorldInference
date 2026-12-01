"""File-backed task queue shared by parallel evaluation workers."""

from __future__ import annotations

import fcntl
import os
from typing import Iterable, Optional


def write_queue(path: str, tasks: Iterable[str]) -> int:
    """Write one task per line; return the number of tasks written."""
    tasks = [t.strip() for t in tasks if t and t.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.writelines(f"{t}\n" for t in tasks)
    return len(tasks)


def pop_task(queue_file: str, lock_file: Optional[str] = None) -> str:
    """Atomically pop the first task; return "" when the queue is empty."""
    lock_file = lock_file or queue_file + ".lock"
    with open(lock_file, "a") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            with open(queue_file, "r") as f:
                lines = [line for line in f.readlines() if line.strip()]
            if not lines:
                return ""
            with open(queue_file, "w") as f:
                f.writelines(lines[1:])
            return lines[0].strip()
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
