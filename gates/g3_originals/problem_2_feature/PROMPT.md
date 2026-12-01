# Feature Request: Parallel Execution, Retries, Timeouts & Failure Policies in `taskflow`

## Context

`taskflow` is an existing DAG workflow runner that currently executes tasks strictly sequentially in topological order. All existing unit tests pass (`pytest`).

Your task is to **design and implement the following feature set** while keeping full backwards compatibility with the existing API and tests.

---

## Feature Specification

### 1. Parallel Execution (`max_workers`)
- Update `WorkflowRunner.__init__(self, hooks: LifecycleHooks | None = None, max_workers: int = 1)` to accept `max_workers: int = 1` (raise `ValueError` if `max_workers < 1`).
- When `max_workers > 1`, tasks whose dependencies have all `COMPLETED` must be scheduled concurrently using a thread pool (up to `max_workers` tasks running at the same time).
- A task must **never** start before all of its declared dependencies have finished with `TaskStatus.COMPLETED`.
- Make `ExecutionContext` thread-safe so concurrent tasks can safely read/write values (`get`, `set`, `get_result`, `set_result`, etc.).
- Ensure `max_workers=1` preserves existing sequential behavior.

### 2. Retry Policy (`RetryPolicy`)
- Add a `RetryPolicy` dataclass (exported from `taskflow` and `taskflow.models`):
  ```python
  @dataclass(frozen=True)
  class RetryPolicy:
      max_retries: int = 0
      delay: float = 0.0
      backoff_factor: float = 1.0
      retry_on: tuple[type[Exception], ...] = (Exception,)
  ```
  - Validate that `max_retries >= 0`, `delay >= 0`, `backoff_factor >= 1.0` (raise `ValueError` otherwise).
- Add an optional `retry_policy: RetryPolicy | None = None` field to `Task`.
- When a task raises an exception matching `retry_on` and retries remain:
  - Wait `delay * (backoff_factor ** attempt_index)` seconds before the next attempt (`attempt_index = 0` for the first retry, `1` for the second retry, etc.).
  - Invoke `hooks.on_task_retry(task, attempt, error)` if registered on `LifecycleHooks` (where `attempt` is 1-based retry number: 1 for first retry, 2 for second retry, ...).
- Add `attempts: int = 1` to `TaskResult` recording the total number of execution attempts made (e.g. `1` if succeeded on first try, `3` if failed twice and succeeded on the 3rd try, `0` if `SKIPPED`).

### 3. Per-Task Timeout (`timeout`)
- Add `TaskTimeoutError(TaskFlowError)` in `taskflow.errors` (and export from `taskflow`).
- Add `TaskStatus.TIMED_OUT` to `TaskStatus`.
- Add an optional `timeout: float | None = None` (seconds; must be `> 0` if provided, else raise `ValueError`) to `Task`.
- If a task attempt exceeds its `timeout`:
  - That attempt fails with `TaskTimeoutError`.
  - If the task has a `retry_policy` where `TaskTimeoutError` matches `retry_on` and retries remain, it should be retried accordingly.
  - If all attempts time out (or no retries apply), the final `TaskResult` must have `status=TaskStatus.TIMED_OUT` and `error=TaskTimeoutError(...)`, and `hooks.on_task_fail(task, error)` must be called.

### 4. Failure Propagation (`continue_on_error`)
- Update `WorkflowRunner.run(self, tasks: Iterable[Task], initial_context: dict[str, Any] | None = None, continue_on_error: bool = False) -> WorkflowResult`:
  - **`continue_on_error=False` (default, fail-fast):** When a task fails (or times out) after exhausting retries, do not start any new tasks; mark all tasks that were not started as `TaskStatus.SKIPPED` (with `attempts=0`). Tasks already running in parallel may finish, and their results are recorded.
  - **`continue_on_error=True`:** Only tasks that directly or transitively depend on a failed/timed-out task are marked `TaskStatus.SKIPPED` (with `attempts=0`). Independent branches of the DAG must continue executing to completion.
- `WorkflowResult.succeeded` should be `True` only when every task in the workflow finished with `TaskStatus.COMPLETED`.

---

## Requirements

1. Maintain full backwards compatibility with all existing APIs and tests.
2. Export `RetryPolicy` and `TaskTimeoutError` from `taskflow`.
3. Write comprehensive unit tests in `tests/` covering parallel speedup/concurrency, retry counts & backoff, exception filtering (`retry_on`), timeouts + timeout retries, fail-fast vs `continue_on_error`, and thread safety.
4. Run `pytest` and ensure all tests pass cleanly and reliably (no flaky timing tests).
