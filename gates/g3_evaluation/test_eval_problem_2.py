"""Hidden evaluation tests for Problem 2 (taskflow feature additions)."""

import threading
import time
import pytest

from taskflow import (
    LifecycleHooks,
    RetryPolicy,
    Task,
    TaskStatus,
    TaskTimeoutError,
    WorkflowRunner,
)


def test_eval_parallel_execution_runs_concurrently():
    barrier = threading.Barrier(3, timeout=2.0)

    def parallel_work(ctx):
        barrier.wait()
        return threading.current_thread().name

    tasks = [
        Task("t1", parallel_work),
        Task("t2", parallel_work),
        Task("t3", parallel_work),
        Task("join", lambda ctx: [ctx.get_result("t1"), ctx.get_result("t2"), ctx.get_result("t3")], depends_on=("t1", "t2", "t3")),
    ]

    result = WorkflowRunner(max_workers=3).run(tasks)
    assert result.succeeded is True
    assert len(result.get("join").value) == 3


def test_eval_parallel_respects_max_workers_limit():
    active = 0
    max_seen = 0
    lock = threading.Lock()

    def work(ctx):
        nonlocal active, max_seen
        with lock:
            active += 1
            max_seen = max(max_seen, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return True

    tasks = [Task(f"t{i}", work) for i in range(6)]
    result = WorkflowRunner(max_workers=2).run(tasks)
    assert result.succeeded is True
    assert max_seen <= 2


def test_eval_invalid_max_workers_raises():
    with pytest.raises(ValueError):
        WorkflowRunner(max_workers=0)


def test_eval_retry_policy_succeeds_after_transient_errors():
    calls = 0
    retry_events: list[tuple[str, int, str]] = []

    def flaky(ctx):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ConnectionError(f"fail {calls}")
        return "ok"

    hooks = LifecycleHooks(
        on_task_retry=lambda task, attempt, err: retry_events.append((task.name, attempt, str(err)))
    )
    policy = RetryPolicy(max_retries=3, delay=0.01, backoff_factor=2.0, retry_on=(ConnectionError,))
    result = WorkflowRunner(hooks=hooks).run([Task("net", flaky, retry_policy=policy)])

    assert result.succeeded is True
    res = result.get("net")
    assert res.value == "ok"
    assert res.attempts == 3
    assert len(retry_events) == 2
    assert retry_events[0][1] == 1
    assert retry_events[1][1] == 2


def test_eval_retry_policy_respects_retry_on_filter():
    calls = 0

    def bad_value(ctx):
        nonlocal calls
        calls += 1
        raise ValueError("not retryable")

    policy = RetryPolicy(max_retries=3, retry_on=(ConnectionError,))
    result = WorkflowRunner().run([Task("t", bad_value, retry_policy=policy)])
    assert result.succeeded is False
    assert calls == 1
    assert result.get("t").attempts == 1
    assert result.get("t").status == TaskStatus.FAILED


def test_eval_retry_policy_validation():
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=-1)
    with pytest.raises(ValueError):
        RetryPolicy(delay=-0.1)
    with pytest.raises(ValueError):
        RetryPolicy(backoff_factor=0.5)


def test_eval_timeout_marks_task_timed_out_and_calls_fail_hook():
    failed_events: list[tuple[str, BaseException]] = []
    hooks = LifecycleHooks(on_task_fail=lambda t, e: failed_events.append((t.name, e)))

    def slow(ctx):
        time.sleep(0.5)
        return "too late"

    result = WorkflowRunner(hooks=hooks).run([Task("slow", slow, timeout=0.05)])
    assert result.succeeded is False
    res = result.get("slow")
    assert res.status == TaskStatus.TIMED_OUT
    assert isinstance(res.error, TaskTimeoutError)
    assert len(failed_events) == 1
    assert isinstance(failed_events[0][1], TaskTimeoutError)


def test_eval_timeout_with_retry_can_recover():
    calls = 0

    def slow_then_fast(ctx):
        nonlocal calls
        calls += 1
        if calls == 1:
            time.sleep(0.3)
        return "recovered"

    policy = RetryPolicy(max_retries=1, delay=0.0, retry_on=(TaskTimeoutError,))
    result = WorkflowRunner().run([Task("t", slow_then_fast, timeout=0.05, retry_policy=policy)])
    assert result.succeeded is True
    assert result.get("t").value == "recovered"
    assert result.get("t").attempts == 2


def test_eval_continue_on_error_runs_independent_branches():
    def fail(ctx):
        raise RuntimeError("branch A failed")

    tasks = [
        Task("a1", fail),
        Task("a2", lambda ctx: "should skip", depends_on=("a1",)),
        Task("a3", lambda ctx: "should skip too", depends_on=("a2",)),
        Task("b1", lambda ctx: 10),
        Task("b2", lambda ctx: ctx.get_result("b1") + 5, depends_on=("b1",)),
    ]

    result = WorkflowRunner(max_workers=2).run(tasks, continue_on_error=True)
    assert result.succeeded is False
    assert result.get("a1").status == TaskStatus.FAILED
    assert result.get("a2").status == TaskStatus.SKIPPED
    assert result.get("a2").attempts == 0
    assert result.get("a3").status == TaskStatus.SKIPPED
    assert result.get("a3").attempts == 0
    assert result.get("b1").status == TaskStatus.COMPLETED
    assert result.get("b2").status == TaskStatus.COMPLETED
    assert result.get("b2").value == 15


def test_eval_fail_fast_skips_unrelated_tasks():
    def fail(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("first", fail),
        Task("second", lambda ctx: 42),
    ]

    result = WorkflowRunner(max_workers=1).run(tasks, continue_on_error=False)
    assert result.succeeded is False
    assert result.get("first").status == TaskStatus.FAILED
    assert result.get("second").status == TaskStatus.SKIPPED
    assert result.get("second").attempts == 0


def test_eval_context_thread_safety():
    def writer(i):
        def fn(ctx):
            ctx.set(f"k{i}", i)
            return ctx.get(f"k{i}")
        return fn

    tasks = [Task(f"t{i}", writer(i)) for i in range(40)]
    result = WorkflowRunner(max_workers=8).run(tasks)
    assert result.succeeded is True
    for i in range(40):
        assert result.get(f"t{i}").value == i
