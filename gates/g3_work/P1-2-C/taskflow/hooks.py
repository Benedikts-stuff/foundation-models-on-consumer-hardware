from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .models import Task, TaskResult


@dataclass
class LifecycleHooks:
    """Optional callbacks invoked during task execution."""

    on_task_start: Callable[[Task], None] | None = None
    on_task_complete: Callable[[Task, TaskResult], None] | None = None
    on_task_fail: Callable[[Task, BaseException], None] | None = None
    on_task_retry: Callable[[Task, int, BaseException], None] | None = None
