from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any, Iterable

from .context import ExecutionContext
from .errors import TaskTimeoutError
from .graph import WorkflowGraph
from .hooks import LifecycleHooks
from .models import Task, TaskResult, TaskStatus, WorkflowResult


class WorkflowRunner:
    """Executes a DAG of tasks in dependency order.

    Tasks whose dependencies have all completed are scheduled on a thread
    pool of up to ``max_workers`` workers. With ``max_workers=1`` (the
    default) the workflow runs strictly sequentially in topological order,
    preserving the original behavior.
    """

    def __init__(self, hooks: LifecycleHooks | None = None, max_workers: int = 1) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self._hooks = hooks or LifecycleHooks()
        self._max_workers = max_workers

    def run(
        self,
        tasks: Iterable[Task],
        initial_context: dict[str, Any] | None = None,
        continue_on_error: bool = False,
    ) -> WorkflowResult:
        graph = WorkflowGraph(tasks)
        ctx = ExecutionContext(initial_context)
        workflow_start = time.monotonic()

        task_list = graph.topological_order()
        dependents: dict[str, list[str]] = {task.name: [] for task in task_list}
        for task in task_list:
            for dep in graph.dependencies_of(task.name):
                dependents[dep].append(task.name)
        remaining: dict[str, int] = {
            task.name: len(graph.dependencies_of(task.name)) for task in task_list
        }

        results: dict[str, TaskResult] = {}
        decided: set[str] = set()
        pending: list[str] = [task.name for task in task_list if remaining[task.name] == 0]
        running: dict[Future, str] = {}
        stop_scheduling = False

        def record_skip(name: str) -> None:
            if name not in decided:
                decided.add(name)
                results[name] = TaskResult(
                    task_name=name,
                    status=TaskStatus.SKIPPED,
                    attempts=0,
                )

        def skip_dependents(failed_name: str) -> None:
            stack = list(dependents[failed_name])
            while stack:
                name = stack.pop()
                if name not in decided:
                    record_skip(name)
                    stack.extend(dependents[name])

        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            while len(decided) < len(task_list):
                # Fill free worker slots with ready tasks. At most
                # ``max_workers`` tasks are ever in flight and nothing is
                # queued beyond that, so when a failure occurs no task that
                # has not started yet can still be running in the pool.
                if not stop_scheduling:
                    while pending and len(running) < self._max_workers:
                        name = pending.pop(0)
                        task = graph.get_task(name)
                        running[pool.submit(self._execute_task, task, ctx)] = name
                if not running:
                    for task in task_list:
                        record_skip(task.name)
                    break

                done, _ = wait(set(running), return_when=FIRST_COMPLETED)
                for future in done:
                    name = running.pop(future)
                    task = graph.get_task(name)
                    result = future.result()
                    decided.add(name)
                    results[name] = result

                    if result.status is TaskStatus.COMPLETED:
                        ctx.set_result(name, result.value)
                        if self._hooks.on_task_complete:
                            self._hooks.on_task_complete(task, result)
                        for dependent in dependents[name]:
                            remaining[dependent] -= 1
                            if remaining[dependent] == 0:
                                pending.append(dependent)
                    else:
                        if self._hooks.on_task_fail:
                            self._hooks.on_task_fail(task, result.error)
                        if continue_on_error:
                            skip_dependents(name)
                        else:
                            stop_scheduling = True
                            # Tasks already running may finish and are
                            # recorded; everything not started is skipped.
                            for other in task_list:
                                if other.name not in running:
                                    record_skip(other.name)

        return WorkflowResult(
            results=results,
            duration=time.monotonic() - workflow_start,
        )

    def _execute_task(self, task: Task, ctx: ExecutionContext) -> TaskResult:
        if self._hooks.on_task_start:
            self._hooks.on_task_start(task)

        policy = task.retry_policy
        max_attempts = (policy.max_retries + 1) if policy is not None else 1

        start = time.monotonic()
        attempts = 0
        value: Any = None
        last_error: BaseException | None = None
        status = TaskStatus.FAILED

        for attempt_index in range(max_attempts):
            attempts = attempt_index + 1
            try:
                value = self._run_with_timeout(task, ctx)
            except Exception as exc:
                last_error = exc
                retryable = (
                    policy is not None
                    and attempt_index + 1 < max_attempts
                    and isinstance(exc, policy.retry_on)
                )
                if retryable:
                    if self._hooks.on_task_retry:
                        self._hooks.on_task_retry(task, attempt_index + 1, exc)
                    sleep_seconds = policy.delay * (
                        policy.backoff_factor**attempt_index
                    )
                    if sleep_seconds > 0:
                        time.sleep(sleep_seconds)
                    continue
                status = (
                    TaskStatus.TIMED_OUT
                    if isinstance(exc, TaskTimeoutError)
                    else TaskStatus.FAILED
                )
                break
            else:
                last_error = None
                status = TaskStatus.COMPLETED
                break

        return TaskResult(
            task_name=task.name,
            status=status,
            value=value,
            error=last_error,
            duration=time.monotonic() - start,
            attempts=attempts,
        )

    @staticmethod
    def _run_with_timeout(task: Task, ctx: ExecutionContext) -> Any:
        if task.timeout is None:
            return task.fn(ctx)

        outcome: dict[str, Any] = {}

        def _target() -> None:
            try:
                outcome["value"] = task.fn(ctx)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
                outcome["error"] = exc

        worker = threading.Thread(
            target=_target, name=f"taskflow-{task.name}", daemon=True
        )
        worker.start()
        worker.join(task.timeout)
        if worker.is_alive():
            raise TaskTimeoutError(
                f"Task '{task.name}' timed out after {task.timeout} seconds"
            )
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("value")
