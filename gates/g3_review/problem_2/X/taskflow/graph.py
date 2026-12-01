from __future__ import annotations

from collections import deque
from typing import Iterable

from .errors import CycleDetectedError, DuplicateTaskError, MissingDependencyError
from .models import Task


class WorkflowGraph:
    """Validated DAG of tasks supporting topological ordering and dependency queries."""

    def __init__(self, tasks: Iterable[Task]) -> None:
        self._tasks: dict[str, Task] = {}
        for task in tasks:
            if task.name in self._tasks:
                raise DuplicateTaskError(f"Duplicate task name: '{task.name}'")
            self._tasks[task.name] = task

        self._dependents: dict[str, list[str]] = {name: [] for name in self._tasks}
        self._dependencies: dict[str, tuple[str, ...]] = {}

        for name, task in self._tasks.items():
            for dep in task.depends_on:
                if dep not in self._tasks:
                    raise MissingDependencyError(
                        f"Task '{name}' depends on unknown task '{dep}'"
                    )
                self._dependents[dep].append(name)
            self._dependencies[name] = tuple(dict.fromkeys(task.depends_on))

        self._order = self._compute_topological_order()

    def _compute_topological_order(self) -> list[str]:
        in_degree = {name: len(deps) for name, deps in self._dependencies.items()}
        queue = deque(name for name, deg in in_degree.items() if deg == 0)
        order: list[str] = []

        while queue:
            current = queue.popleft()
            order.append(current)
            for nxt in self._dependents[current]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(order) != len(self._tasks):
            raise CycleDetectedError("Workflow graph contains a dependency cycle")
        return order

    def topological_order(self) -> list[Task]:
        return [self._tasks[name] for name in self._order]

    def get_task(self, name: str) -> Task:
        return self._tasks[name]

    def dependencies_of(self, name: str) -> tuple[str, ...]:
        return self._dependencies[name]

    def dependents_of(self, name: str) -> list[str]:
        return list(self._dependents[name])

    def __len__(self) -> int:
        return len(self._tasks)
