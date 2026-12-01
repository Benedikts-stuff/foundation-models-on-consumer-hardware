from __future__ import annotations

import time
from typing import Any, Iterable

from .context import ExecutionContext
from .graph import WorkflowGraph
from .hooks import LifecycleHooks
from .models import Task, TaskResult, TaskStatus, WorkflowResult


class WorkflowRunner:
    """Executes a DAG of tasks in dependency order."""

    def __init__(self, hooks: LifecycleHooks | None = None) -> None:
        self._hooks = hooks or LifecycleHooks()

    def run(
        self,
        tasks: Iterable[Task],
        initial_context: dict[str, Any] | None = None,
    ) -> WorkflowResult:
        graph = WorkflowGraph(tasks)
        ctx = ExecutionContext(initial_context)
        workflow_start = time.monotonic()
        results: dict[str, TaskResult] = {}
        failed = False

        for task in graph.topological_order():
            if failed:
                results[task.name] = TaskResult(
                    task_name=task.name,
                    status=TaskStatus.SKIPPED,
                )
                continue

            if self._hooks.on_task_start:
                self._hooks.on_task_start(task)

            task_start = time.monotonic()
            try:
                value = task.fn(ctx)
                duration = time.monotonic() - task_start
                ctx.set_result(task.name, value)
                res = TaskResult(
                    task_name=task.name,
                    status=TaskStatus.COMPLETED,
                    value=value,
                    duration=duration,
                )
                results[task.name] = res
                if self._hooks.on_task_complete:
                    self._hooks.on_task_complete(task, res)
            except Exception as exc:
                duration = time.monotonic() - task_start
                res = TaskResult(
                    task_name=task.name,
                    status=TaskStatus.FAILED,
                    error=exc,
                    duration=duration,
                )
                results[task.name] = res
                failed = True
                if self._hooks.on_task_fail:
                    self._hooks.on_task_fail(task, exc)

        return WorkflowResult(
            results=results,
            duration=time.monotonic() - workflow_start,
        )
