from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .context import ExecutionContext


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Task:
    name: str
    fn: Callable[[ExecutionContext], Any]
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Task name must be non-empty")
        if isinstance(self.depends_on, list):
            self.depends_on = tuple(self.depends_on)


@dataclass
class TaskResult:
    task_name: str
    status: TaskStatus
    value: Any = None
    error: BaseException | None = None
    duration: float = 0.0


@dataclass
class WorkflowResult:
    results: dict[str, TaskResult] = field(default_factory=dict)
    duration: float = 0.0

    @property
    def succeeded(self) -> bool:
        return all(r.status == TaskStatus.COMPLETED for r in self.results.values())

    def get(self, task_name: str) -> TaskResult:
        return self.results[task_name]
