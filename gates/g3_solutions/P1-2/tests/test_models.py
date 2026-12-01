import dataclasses

import pytest

from taskflow import (
    RetryPolicy,
    Task,
    TaskResult,
    TaskStatus,
    TaskTimeoutError,
    WorkflowRunner,
)
from taskflow.errors import TaskFlowError, TaskTimeoutError as ErrorsModuleTimeout
from taskflow.models import RetryPolicy as ModelsRetryPolicy


def test_retry_policy_exported_from_package():
    assert RetryPolicy is ModelsRetryPolicy
    assert dataclasses.is_dataclass(RetryPolicy)


def test_task_timeout_error_exported_from_package():
    assert TaskTimeoutError is ErrorsModuleTimeout
    assert issubclass(TaskTimeoutError, TaskFlowError)


def test_task_status_has_timed_out():
    assert TaskStatus.TIMED_OUT.value == "timed_out"
    assert TaskStatus("timed_out") is TaskStatus.TIMED_OUT


def test_task_result_attempts_defaults_to_one():
    result = TaskResult(task_name="t", status=TaskStatus.COMPLETED)
    assert result.attempts == 1


def test_task_result_accepts_explicit_attempts():
    result = TaskResult(task_name="t", status=TaskStatus.SKIPPED, attempts=0)
    assert result.attempts == 0


def test_task_accepts_retry_policy_and_timeout():
    policy = RetryPolicy(max_retries=2)
    task = Task("t", lambda ctx: None, retry_policy=policy, timeout=1.5)
    assert task.retry_policy is policy
    assert task.timeout == 1.5


def test_task_defaults_for_new_fields():
    task = Task("t", lambda ctx: None)
    assert task.retry_policy is None
    assert task.timeout is None


def test_task_backwards_compatible_positional_args():
    task = Task("t", lambda ctx: None, ("dep",))
    assert task.depends_on == ("dep",)

    # depends_on still accepts a list and normalizes to a tuple.
    task = Task("t", lambda ctx: None, ["dep1", "dep2"])
    assert task.depends_on == ("dep1", "dep2")


def test_task_empty_name_still_rejected():
    with pytest.raises(ValueError):
        Task("   ", lambda ctx: None)


def test_workflow_runner_backwards_compatible_signature():
    runner = WorkflowRunner()
    result = runner.run([Task("a", lambda ctx: 1)])
    assert result.succeeded is True

    runner_with_hooks = WorkflowRunner(hooks=None)
    result = runner_with_hooks.run([Task("a", lambda ctx: 2)], initial_context={"x": 1})
    assert result.get("a").value == 2


def test_workflow_result_contains_all_tasks():
    result = WorkflowRunner(max_workers=2).run(
        [Task("a", lambda ctx: 1), Task("b", lambda ctx: 2, depends_on=("a",))]
    )
    assert set(result.results) == {"a", "b"}
    assert result.duration >= 0
