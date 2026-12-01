from __future__ import annotations

from typing import Any


class ExecutionContext:
    """Shared state and completed task outputs available during workflow execution."""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = dict(initial) if initial else {}
        self._results: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def has(self, key: str) -> bool:
        return key in self._data

    def get_result(self, task_name: str) -> Any:
        if task_name not in self._results:
            raise KeyError(f"No result recorded for task '{task_name}'")
        return self._results[task_name]

    def set_result(self, task_name: str, value: Any) -> None:
        self._results[task_name] = value

    def snapshot(self) -> dict[str, Any]:
        return dict(self._data)
