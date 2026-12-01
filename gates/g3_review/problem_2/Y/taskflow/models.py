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
    TIMED_OUT = "timed_out"


@dataclass(frozen=True)
class RetryPolicy:
    """Describes how many times and how long to wait before retrying a failed task."""

    max_retries: int = 0
    delay: float = 0.0
    backoff_factor: float = 1.0
    retry_on: tuple[type[Exception], ...] = (Exception,)

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("RetryPolicy.max_retries must be >= 0")
        if self.delay < 0:
            raise ValueError("RetryPolicy.delay must be >= 0")
        if self.backoff_factor < 1.0:
            raise ValueError("RetryPolicy.backoff_factor must be >= 1.0")


@dataclass
class Task:
    name: str
    fn: Callable[[ExecutionContext], Any]
    depends_on: tuple[str, ...] = ()
    retry_policy: RetryPolicy | None = None
    timeout: float | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Task name must be non-empty")
        if isinstance(self.depends_on, list):
            self.depends_on = tuple(self.depends_on)
        if self.timeout is not None and not (self.timeout > 0):
            raise ValueError("Task timeout must be > 0 if provided")


@dataclass
class TaskResult:
    task_name: str
    status: TaskStatus
    value: Any = None
    error: BaseException | None = None
    duration: float = 0.0
    attempts: int = 1


@dataclass
class WorkflowResult:
    results: dict[str, TaskResult] = field(default_factory=dict)
    duration: float = 0.0

    @property
    def succeeded(self) -> bool:
        return all(r.status == TaskStatus.COMPLETED for r in self.results.values())

    def get(self, task_name: str) -> TaskResult:
        return self.results[task_name]
