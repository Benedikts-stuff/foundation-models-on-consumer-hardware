import dataclasses

import pytest

import taskflow.runner
from taskflow import (
    LifecycleHooks,
    RetryPolicy,
    Task,
    TaskStatus,
    WorkflowRunner,
)


def test_retry_policy_defaults():
    policy = RetryPolicy()
    assert policy.max_retries == 0
    assert policy.delay == 0.0
    assert policy.backoff_factor == 1.0
    assert policy.retry_on == (Exception,)


def test_retry_policy_frozen():
    policy = RetryPolicy(max_retries=2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.max_retries = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_retries": -1},
        {"delay": -0.5},
        {"backoff_factor": 0.5},
    ],
)
def test_retry_policy_invalid_values_raise(kwargs):
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


def test_retry_policy_accepts_valid_values():
    policy = RetryPolicy(max_retries=0, delay=0.0, backoff_factor=1.0)
    assert policy.max_retries == 0


def test_success_on_first_try_records_one_attempt():
    task = Task("t", lambda ctx: 42, retry_policy=RetryPolicy(max_retries=3))
    result = WorkflowRunner().run([task])

    assert result.succeeded is True
    assert result.get("t").attempts == 1
    assert result.get("t").value == 42


def test_no_retry_by_default():
    calls = {"count": 0}

    def fn(ctx):
        calls["count"] += 1
        raise RuntimeError("boom")

    result = WorkflowRunner().run([Task("t", fn)])
    assert result.get("t").status is TaskStatus.FAILED
    assert result.get("t").attempts == 1
    assert calls["count"] == 1


def test_retry_succeeds_after_failures():
    calls = {"count": 0}

    def flaky(ctx):
        calls["count"] += 1
        if calls["count"] < 3:
            raise ValueError(f"fail {calls['count']}")
        return "recovered"

    task = Task(
        "t",
        flaky,
        retry_policy=RetryPolicy(max_retries=3, retry_on=(ValueError,)),
    )
    result = WorkflowRunner().run([task])

    assert result.succeeded is True
    assert result.get("t").value == "recovered"
    assert result.get("t").attempts == 3
    assert calls["count"] == 3


def test_retry_exhaustion_fails_task():
    calls = {"count": 0}
    retries_seen: list[int] = []
    fail_hook_calls: list[str] = []

    def fn(ctx):
        calls["count"] += 1
        raise ValueError("always fails")

    hooks = LifecycleHooks(
        on_task_retry=lambda t, attempt, error: retries_seen.append(attempt),
        on_task_fail=lambda t, e: fail_hook_calls.append(t.name),
    )
    task = Task("t", fn, retry_policy=RetryPolicy(max_retries=2))
    result = WorkflowRunner(hooks=hooks).run([task])

    assert result.succeeded is False
    assert result.get("t").status is TaskStatus.FAILED
    assert result.get("t").attempts == 3
    assert calls["count"] == 3
    assert retries_seen == [1, 2]
    assert fail_hook_calls == ["t"]
    assert isinstance(result.get("t").error, ValueError)


def test_retry_delays_follow_backoff_schedule(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(
        taskflow.runner.time, "sleep", lambda s: sleeps.append(s)
    )

    def fn(ctx):
        raise ValueError("always fails")

    task = Task(
        "t",
        fn,
        retry_policy=RetryPolicy(max_retries=3, delay=0.1, backoff_factor=2.0),
    )
    result = WorkflowRunner().run([task])

    assert result.get("t").status is TaskStatus.FAILED
    assert result.get("t").attempts == 4
    assert sleeps == [0.1, 0.2, 0.4]


def test_retry_with_zero_delay_does_not_sleep(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(taskflow.runner.time, "sleep", lambda s: sleeps.append(s))

    calls = {"count": 0}

    def flaky(ctx):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("first")
        return "ok"

    task = Task("t", flaky, retry_policy=RetryPolicy(max_retries=1))
    result = WorkflowRunner().run([task])

    assert result.succeeded is True
    assert sleeps == []


def test_retry_on_filters_non_matching_exceptions():
    calls = {"count": 0}

    def fn(ctx):
        calls["count"] += 1
        raise TypeError("not retried")

    task = Task(
        "t",
        fn,
        retry_policy=RetryPolicy(max_retries=5, retry_on=(ValueError,)),
    )
    result = WorkflowRunner().run([task])

    assert result.get("t").status is TaskStatus.FAILED
    assert result.get("t").attempts == 1
    assert calls["count"] == 1
    assert isinstance(result.get("t").error, TypeError)


def test_retry_on_matches_subclasses():
    class SpecificError(ValueError):
        pass

    calls = {"count": 0}

    def fn(ctx):
        calls["count"] += 1
        if calls["count"] == 1:
            raise SpecificError("subclass")
        return "ok"

    task = Task(
        "t",
        fn,
        retry_policy=RetryPolicy(max_retries=2, retry_on=(ValueError,)),
    )
    result = WorkflowRunner().run([task])

    assert result.succeeded is True
    assert calls["count"] == 2


def test_retry_error_object_passed_to_hook():
    seen_errors: list[BaseException] = []
    calls = {"count": 0}

    def fn(ctx):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ValueError("first failure")
        return "ok"

    hooks = LifecycleHooks(on_task_retry=lambda t, attempt, error: seen_errors.append(error))
    task = Task("t", fn, retry_policy=RetryPolicy(max_retries=2))
    result = WorkflowRunner(hooks=hooks).run([task])

    assert result.succeeded is True
    assert len(seen_errors) == 1
    assert isinstance(seen_errors[0], ValueError)
    assert str(seen_errors[0]) == "first failure"


def test_retry_duration_covers_all_attempts():
    def fn(ctx):
        raise ValueError("always fails")

    task = Task("t", fn, retry_policy=RetryPolicy(max_retries=2, delay=0.05))
    result = WorkflowRunner().run([task])

    assert result.get("t").attempts == 3
    # Two sleeps of 0.05s (backoff 1.0) must be included in the duration.
    assert result.get("t").duration >= 0.1
