import time

from taskflow import (
    LifecycleHooks,
    Task,
    TaskStatus,
    WorkflowRunner,
)


def test_fail_fast_is_default_and_skips_all_not_started():
    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", lambda ctx: 1),
        Task("b", boom),
        Task("c", lambda ctx: 3, depends_on=("b",)),
        Task("d", lambda ctx: 4, depends_on=("c",)),
        Task("e", lambda ctx: 5),
    ]
    result = WorkflowRunner().run(tasks)

    assert result.succeeded is False
    assert result.get("a").status is TaskStatus.COMPLETED
    assert result.get("b").status is TaskStatus.FAILED
    for name in ("c", "d", "e"):
        assert result.get(name).status is TaskStatus.SKIPPED
        assert result.get(name).attempts == 0


def test_fail_fast_independent_tasks_after_failure_are_skipped():
    fail_hook_calls: list[str] = []
    hooks = LifecycleHooks(on_task_fail=lambda t, e: fail_hook_calls.append(t.name))

    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("b", lambda ctx: 1),
        Task("c", lambda ctx: 2, depends_on=("a",)),
    ]
    result = WorkflowRunner(hooks=hooks, max_workers=1).run(tasks)

    assert fail_hook_calls == ["a"]
    assert result.get("a").status is TaskStatus.FAILED
    assert result.get("b").status is TaskStatus.SKIPPED
    assert result.get("c").status is TaskStatus.SKIPPED
    assert result.succeeded is False


def test_fail_fast_lets_in_flight_tasks_finish():
    """In parallel mode, tasks already running when a failure occurs
    complete and their real results are recorded."""

    def slow_boom(ctx):
        time.sleep(0.15)
        raise RuntimeError("boom")

    def fast(ctx):
        time.sleep(0.02)
        return "fast-done"

    tasks = [
        Task("a", slow_boom),
        Task("b", fast),
        Task("c", lambda ctx: 1, depends_on=("a",)),
        Task("d", lambda ctx: 2, depends_on=("b",)),
    ]
    result = WorkflowRunner(max_workers=2).run(tasks)

    # b (and its dependent d) start before a fails, so they finish for real.
    assert result.get("a").status is TaskStatus.FAILED
    assert result.get("b").status is TaskStatus.COMPLETED
    assert result.get("b").value == "fast-done"
    assert result.get("c").status is TaskStatus.SKIPPED
    # d could have finished before the failure; either COMPLETED or SKIPPED
    # is acceptable, but it must never be started after the failure.
    assert result.get("d").status in (TaskStatus.COMPLETED, TaskStatus.SKIPPED)


def test_continue_on_error_runs_independent_branches():
    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("c", lambda ctx: 1, depends_on=("a",)),
        Task("d", lambda ctx: 2, depends_on=("c",)),
        Task("b", lambda ctx: "b-ok"),
        Task("e", lambda ctx: "e-ok", depends_on=("b",)),
    ]
    result = WorkflowRunner(max_workers=4).run(tasks, continue_on_error=True)

    assert result.succeeded is False
    assert result.get("a").status is TaskStatus.FAILED
    assert result.get("c").status is TaskStatus.SKIPPED
    assert result.get("d").status is TaskStatus.SKIPPED
    assert result.get("c").attempts == 0
    assert result.get("d").attempts == 0
    assert result.get("b").status is TaskStatus.COMPLETED
    assert result.get("b").value == "b-ok"
    assert result.get("e").status is TaskStatus.COMPLETED
    assert result.get("e").value == "e-ok"


def test_continue_on_error_transitive_skip():
    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("b", lambda ctx: 1, depends_on=("a",)),
        Task("c", lambda ctx: 2, depends_on=("b",)),
        Task("d", lambda ctx: 3, depends_on=("c",)),
        Task("independent", lambda ctx: "ok"),
    ]
    result = WorkflowRunner(max_workers=3).run(tasks, continue_on_error=True)

    assert result.get("a").status is TaskStatus.FAILED
    assert result.get("b").status is TaskStatus.SKIPPED
    assert result.get("c").status is TaskStatus.SKIPPED
    assert result.get("d").status is TaskStatus.SKIPPED
    assert result.get("independent").status is TaskStatus.COMPLETED


def test_continue_on_error_multiple_failures():
    def boom(ctx):
        raise RuntimeError("boom")

    fail_hook_calls: list[str] = []
    hooks = LifecycleHooks(on_task_fail=lambda t, e: fail_hook_calls.append(t.name))

    tasks = [
        Task("a", boom),
        Task("b", boom),
        Task("a_child", lambda ctx: 1, depends_on=("a",)),
        Task("b_child", lambda ctx: 2, depends_on=("b",)),
        Task("ok", lambda ctx: "fine"),
    ]
    result = WorkflowRunner(hooks=hooks, max_workers=4).run(tasks, continue_on_error=True)

    assert result.succeeded is False
    assert result.get("a").status is TaskStatus.FAILED
    assert result.get("b").status is TaskStatus.FAILED
    assert result.get("a_child").status is TaskStatus.SKIPPED
    assert result.get("b_child").status is TaskStatus.SKIPPED
    assert result.get("ok").status is TaskStatus.COMPLETED
    assert sorted(fail_hook_calls) == ["a", "b"]


def test_continue_on_error_diamond_dependency():
    """A task with two deps: one failed, one succeeded -> must be skipped."""

    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("b", lambda ctx: "b-ok"),
        Task("c", lambda ctx: 1, depends_on=("a", "b")),
        Task("d", lambda ctx: 2, depends_on=("c",)),
    ]
    result = WorkflowRunner(max_workers=4).run(tasks, continue_on_error=True)

    assert result.get("b").status is TaskStatus.COMPLETED
    assert result.get("c").status is TaskStatus.SKIPPED
    assert result.get("d").status is TaskStatus.SKIPPED


def test_succeeded_requires_every_task_completed():
    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("b", lambda ctx: 1),
        Task("c", lambda ctx: 2, depends_on=("a",)),
    ]
    result = WorkflowRunner(max_workers=4).run(tasks, continue_on_error=True)

    # b completed, a failed, c skipped -> overall failure.
    assert result.get("b").status is TaskStatus.COMPLETED
    assert result.succeeded is False


def test_succeeded_true_when_all_completed_with_continue_on_error():
    tasks = [Task("a", lambda ctx: 1), Task("b", lambda ctx: 2)]
    result = WorkflowRunner(max_workers=2).run(tasks, continue_on_error=True)
    assert result.succeeded is True


def test_fail_fast_skips_with_zero_attempts_even_in_parallel():
    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("b", lambda ctx: 1, depends_on=("a",)),
        Task("c", lambda ctx: 2, depends_on=("b",)),
    ]
    result = WorkflowRunner(max_workers=4).run(tasks)

    assert result.get("b").status is TaskStatus.SKIPPED
    assert result.get("b").attempts == 0
    assert result.get("c").status is TaskStatus.SKIPPED
    assert result.get("c").attempts == 0


def test_fail_fast_with_continue_flag_false_kwarg():
    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("b", lambda ctx: 1),
    ]
    result = WorkflowRunner().run(tasks, continue_on_error=False)

    assert result.get("a").status is TaskStatus.FAILED
    assert result.get("b").status is TaskStatus.SKIPPED
