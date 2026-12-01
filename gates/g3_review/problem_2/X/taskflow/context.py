from __future__ import annotations

import threading
from typing import Any


class ExecutionContext:
    """Shared state and completed task outputs available during workflow execution.

    Thread-safe: all operations are guarded by a re-entrant lock so concurrent
    tasks can safely read and write values.
    """

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = dict(initial) if initial else {}
        self._results: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value

    def has(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def get_result(self, task_name: str) -> Any:
        with self._lock:
            if task_name not in self._results:
                raise KeyError(f"No result recorded for task '{task_name}'")
            return self._results[task_name]

    def set_result(self, task_name: str, value: Any) -> None:
        with self._lock:
            self._results[task_name] = value

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)
