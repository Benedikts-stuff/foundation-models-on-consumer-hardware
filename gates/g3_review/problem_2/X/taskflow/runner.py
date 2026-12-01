from __future__ import annotations

import time
from concurrent import futures
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from typing import Any, Iterable

from .context import ExecutionContext
from .errors import TaskTimeoutError
from .graph import WorkflowGraph
from .hooks import LifecycleHooks
from .models import RetryPolicy, Task, TaskResult, TaskStatus, WorkflowResult

_FAILED_STATUSES = (TaskStatus.FAILED, TaskStatus.TIMED_OUT)


def _skipped_result(task_name: str) -> TaskResult:
    return TaskResult(task_name=task_name, status=TaskStatus.SKIPPED, attempts=0)


class WorkflowRunner:
    """Executes a DAG of tasks in dependency order.

    With ``max_workers > 1``, independent tasks run concurrently on a thread
    pool. Tasks never start before all of their dependencies have completed.
    """

    def __init__(
        self,
        hooks: LifecycleHooks | None = None,
        max_workers: int = 1,
    ) -> None:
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
        ordered = graph.topological_order()
        names = [task.name for task in ordered]
        ctx = ExecutionContext(initial_context)
        workflow_start = time.monotonic()
        results: dict[str, TaskResult] = {}

        if self._max_workers > 1:
            self._run_parallel(graph, ordered, names, ctx, results, continue_on_error)
        else:
            self._run_sequential(graph, ordered, ctx, results, continue_on_error)

        return WorkflowResult(
            results=results,
            duration=time.monotonic() - workflow_start,
        )

    # ------------------------------------------------------------------
    # Sequential execution (max_workers == 1, legacy behavior)
    # ------------------------------------------------------------------

    def _run_sequential(
        self,
        graph: WorkflowGraph,
        ordered: list[Task],
        ctx: ExecutionContext,
        results: dict[str, TaskResult],
        continue_on_error: bool,
    ) -> None:
        fail_fast_latched = False
        skip_set: set[str] = set()

        for task in ordered:
            if fail_fast_latched or task.name in skip_set:
                results[task.name] = _skipped_result(task.name)
                continue

            res = self._execute_task(task, ctx)
            results[task.name] = res

            if res.status in _FAILED_STATUSES:
                if continue_on_error:
                    skip_set |= self._transitive_dependents(graph, task.name)
                else:
                    fail_fast_latched = True

    # ------------------------------------------------------------------
    # Parallel execution (max_workers > 1)
    # ------------------------------------------------------------------

    def _run_parallel(
        self,
        graph: WorkflowGraph,
        ordered: list[Task],
        names: list[str],
        ctx: ExecutionContext,
        results: dict[str, TaskResult],
        continue_on_error: bool,
    ) -> None:
        completed: set[str] = set()
        failed: set[str] = set()
        started: set[str] = set()
        running: dict[Future, str] = {}
        deps = {name: graph.dependencies_of(name) for name in names}

        def dispatch_ready(pool: ThreadPoolExecutor) -> None:
            for task in ordered:
                if len(running) >= self._max_workers:
                    return
                name = task.name
                if name in started:
                    continue
                if all(dep in completed for dep in deps[name]):
                    started.add(name)
                    running[pool.submit(self._execute_task, task, ctx)] = name

        pool = ThreadPoolExecutor(max_workers=self._max_workers)
        try:
            while len(results) < len(names):
                if not continue_on_error and failed:
                    # Fail-fast: stop dispatching; everything not started is skipped.
                    for name in names:
                        if name not in started and name not in results:
                            results[name] = _skipped_result(name)
                    if not running:
                        break
                else:
                    dispatch_ready(pool)
                    if not running:
                        # No progress possible (cannot happen in a valid DAG);
                        # record the remainder as skipped to avoid hanging.
                        for name in names:
                            if name not in results:
                                results[name] = _skipped_result(name)
                        break

                done, _ = futures.wait(list(running), return_when=FIRST_COMPLETED)
                for future in done:
                    name = running.pop(future)
                    res = future.result()
                    results[name] = res
                    if res.status == TaskStatus.COMPLETED:
                        completed.add(name)
                    else:
                        failed.add(name)
                        if continue_on_error:
                            for dep_name in self._transitive_dependents(graph, name):
                                if dep_name not in started and dep_name not in results:
                                    results[dep_name] = _skipped_result(dep_name)
        finally:
            # wait=False so an error/interrupt in the scheduler is not held up
            # by tasks still running (or sleeping between retries) in workers.
            pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    # Per-task execution: start hook, timeout, retries, end hooks
    # ------------------------------------------------------------------

    def _execute_task(self, task: Task, ctx: ExecutionContext) -> TaskResult:
        if self._hooks.on_task_start:
            self._hooks.on_task_start(task)

        policy = task.retry_policy or RetryPolicy()
        total_start = time.monotonic()
        attempt = 0
        error: BaseException | None = None

        while True:
            attempt += 1
            try:
                value = self._run_attempt(task, ctx)
            except Exception as exc:
                error = exc
            else:
                ctx.set_result(task.name, value)
                res = TaskResult(
                    task_name=task.name,
                    status=TaskStatus.COMPLETED,
                    value=value,
                    duration=time.monotonic() - total_start,
                    attempts=attempt,
                )
                if self._hooks.on_task_complete:
                    self._hooks.on_task_complete(task, res)
                return res

            # The attempt failed: decide whether a retry is allowed.
            if attempt - 1 >= policy.max_retries:
                break
            if not isinstance(error, policy.retry_on):
                break
            if self._hooks.on_task_retry:
                self._hooks.on_task_retry(task, attempt, error)
            sleep_for = policy.delay * (policy.backoff_factor ** (attempt - 1))
            if sleep_for > 0:
                time.sleep(sleep_for)

        status = TaskStatus.TIMED_OUT if isinstance(error, TaskTimeoutError) else TaskStatus.FAILED
        res = TaskResult(
            task_name=task.name,
            status=status,
            error=error,
            duration=time.monotonic() - total_start,
            attempts=attempt,
        )
        if self._hooks.on_task_fail:
            self._hooks.on_task_fail(task, error)
        return res

    def _run_attempt(self, task: Task, ctx: ExecutionContext) -> Any:
        if task.timeout is None:
            return task.fn(ctx)

        # Run the attempt on a dedicated thread so it can be abandoned after
        # the deadline. (Python cannot forcibly kill threads; the abandoned
        # attempt keeps running in the background until it returns.)
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(task.fn, ctx)
        try:
            return future.result(timeout=task.timeout)
        except futures.TimeoutError:
            if future.done():
                # The task itself raised a timeout exception; re-raise it as-is.
                raise
            raise TaskTimeoutError(
                f"Task '{task.name}' timed out after {task.timeout} seconds"
            ) from None
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    # Graph helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _transitive_dependents(graph: WorkflowGraph, name: str) -> set[str]:
        seen: set[str] = set()
        stack = list(graph.dependents_of(name))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(graph.dependents_of(current))
        return seen
