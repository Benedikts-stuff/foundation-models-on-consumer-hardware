import time

import pytest

from taskflow import (
    LifecycleHooks,
    RetryPolicy,
    Task,
    TaskFlowError,
    TaskStatus,
    TaskTimeoutError,
    WorkflowRunner,
)


def test_timeout_marks_task_timed_out():
    def slow(ctx):
        time.sleep(1.0)

    task = Task("t", slow, timeout=0.05)
    result = WorkflowRunner().run([task])

    res = result.get("t")
    assert res.status is TaskStatus.TIMED_OUT
    assert isinstance(res.error, TaskTimeoutError)
    assert isinstance(res.error, TaskFlowError)
    assert result.succeeded is False


def test_timeout_hook_receives_timeout_error():
    failures: list[BaseException] = []

    def slow(ctx):
        time.sleep(1.0)

    hooks = LifecycleHooks(on_task_fail=lambda t, e: failures.append(e))
    task = Task("t", slow, timeout=0.05)
    result = WorkflowRunner(hooks=hooks).run([task])

    assert len(failures) == 1
    assert isinstance(failures[0], TaskTimeoutError)
    assert result.get("t").status is TaskStatus.TIMED_OUT


def test_timeout_not_triggered_for_fast_task():
    task = Task("t", lambda ctx: time.sleep(0.01) or "fast", timeout=5.0)
    result = WorkflowRunner().run([task])

    assert result.succeeded is True
    assert result.get("t").value == "fast"
    assert result.get("t").attempts == 1


def test_timeout_returns_control_without_waiting_for_full_sleep():
    def very_slow(ctx):
        time.sleep(2.0)

    task = Task("t", very_slow, timeout=0.05)
    start = time.monotonic()
    result = WorkflowRunner().run([task])
    elapsed = time.monotonic() - start

    assert result.get("t").status is TaskStatus.TIMED_OUT
    # The runner must not wait for the orphaned 2s sleep to finish.
    assert elapsed < 1.0


def test_task_timeout_validation():
    with pytest.raises(ValueError):
        Task("t", lambda ctx: None, timeout=0)
    with pytest.raises(ValueError):
        Task("t", lambda ctx: None, timeout=-1)
    with pytest.raises(ValueError):
        Task("t", lambda ctx: None, timeout=float("nan"))
    # No timeout / valid timeout are fine.
    Task("t", lambda ctx: None)
    Task("t", lambda ctx: None, timeout=0.5)


def test_timeout_is_retried_when_policy_allows():
    calls = {"count": 0}

    def flaky_slow(ctx):
        calls["count"] += 1
        if calls["count"] < 3:
            time.sleep(1.0)
        return "recovered"

    task = Task(
        "t",
        flaky_slow,
        timeout=0.05,
        retry_policy=RetryPolicy(max_retries=3, retry_on=(TaskTimeoutError,)),
    )
    result = WorkflowRunner().run([task])

    assert result.succeeded is True
    assert result.get("t").value == "recovered"
    assert result.get("t").attempts == 3


def test_timeout_exhausts_retries_and_stays_timed_out():
    calls = {"count": 0}

    def always_slow(ctx):
        calls["count"] += 1
        time.sleep(1.0)

    task = Task(
        "t",
        always_slow,
        timeout=0.05,
        retry_policy=RetryPolicy(max_retries=1, retry_on=(TaskTimeoutError,)),
    )
    result = WorkflowRunner().run([task])

    assert result.get("t").status is TaskStatus.TIMED_OUT
    assert result.get("t").attempts == 2
    assert calls["count"] == 2
    assert isinstance(result.get("t").error, TaskTimeoutError)


def test_timeout_not_retried_when_policy_does_not_match():
    calls = {"count": 0}

    def slow(ctx):
        calls["count"] += 1
        time.sleep(1.0)

    task = Task(
        "t",
        slow,
        timeout=0.05,
        retry_policy=RetryPolicy(max_retries=3, retry_on=(ValueError,)),
    )
    result = WorkflowRunner().run([task])

    assert result.get("t").status is TaskStatus.TIMED_OUT
    assert result.get("t").attempts == 1
    assert calls["count"] == 1


def test_timeout_applies_per_attempt():
    """Each attempt gets its own fresh timeout budget."""
    calls = {"count": 0}

    def slow_first(ctx):
        calls["count"] += 1
        if calls["count"] == 1:
            time.sleep(0.3)
        return "ok"

    task = Task(
        "t",
        slow_first,
        timeout=0.1,
        retry_policy=RetryPolicy(max_retries=1, retry_on=(TaskTimeoutError,)),
    )
    result = WorkflowRunner().run([task])

    assert result.succeeded is True
    assert result.get("t").attempts == 2


def test_timeout_task_skips_downstream_by_default():
    def slow(ctx):
        time.sleep(1.0)

    tasks = [
        Task("t", slow, timeout=0.05),
        Task("child", lambda ctx: 1, depends_on=("t",)),
    ]
    result = WorkflowRunner().run(tasks)

    assert result.get("t").status is TaskStatus.TIMED_OUT
    assert result.get("child").status is TaskStatus.SKIPPED
    assert result.get("child").attempts == 0
