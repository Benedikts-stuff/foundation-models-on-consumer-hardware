# taskflow

A lightweight Python DAG workflow execution engine.

## Features
- Declarative task dependencies with cycle detection & topological sorting
- Shared, thread-safe `ExecutionContext` for passing data between tasks
- Parallel execution via `WorkflowRunner(max_workers=N)` (default `1` = sequential)
- Per-task retry policies (`RetryPolicy`) with delay/backoff and `retry_on` exception filtering
- Per-task timeouts (`Task.timeout`) with `TaskStatus.TIMED_OUT` and `TaskTimeoutError`
- Failure propagation control: fail-fast by default, or `continue_on_error=True` to
  keep independent branches of the DAG running
- Lifecycle hooks (`on_task_start`, `on_task_complete`, `on_task_fail`, `on_task_retry`)
- Structured `WorkflowResult` and `TaskResult` reporting (incl. per-task `attempts`)

## Quick Example

```python
from taskflow import RetryPolicy, Task, WorkflowRunner

def fetch(ctx):
    return ctx.get("url")

tasks = [
    Task(
        "fetch",
        fetch,
        timeout=5.0,
        retry_policy=RetryPolicy(max_retries=3, delay=0.5, backoff_factor=2.0),
    ),
    Task("parse", lambda ctx: ctx.get_result("fetch"), depends_on=("fetch",)),
]

result = WorkflowRunner(max_workers=4).run(tasks, initial_context={"url": "..."})
print(result.succeeded, result.get("fetch").attempts)
```

## Running Tests

```bash
pytest
```
