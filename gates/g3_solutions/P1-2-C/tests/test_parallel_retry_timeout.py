import random
import threading
import time

import pytest

from taskflow import (
    ExecutionContext,
    LifecycleHooks,
    RetryPolicy,
    Task,
    TaskFlowError,
    TaskResult,
    TaskStatus,
    TaskTimeoutError,
    WorkflowRunner,
)


def _noop(ctx):
    return None


# ----------------------------------------------------------------------
# Exports & validation
# ----------------------------------------------------------------------


def test_exports():
    from taskflow import RetryPolicy as TopLevelPolicy
    from taskflow import TaskTimeoutError as TopLevelTimeout
    from taskflow.models import RetryPolicy as ModelsPolicy

    assert TopLevelPolicy is ModelsPolicy
    assert issubclass(TopLevelTimeout, TaskFlowError)
    assert TaskStatus.TIMED_OUT.value == "timed_out"


def test_retry_policy_validation():
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=-1)
    with pytest.raises(ValueError):
        RetryPolicy(delay=-0.1)
    with pytest.raises(ValueError):
        RetryPolicy(backoff_factor=0.5)

    policy = RetryPolicy()
    assert policy.max_retries == 0
    assert policy.delay == 0.0
    assert policy.backoff_factor == 1.0
    assert policy.retry_on == (Exception,)
    with pytest.raises(AttributeError):
        policy.max_retries = 3  # type: ignore[misc]


def test_task_timeout_validation():
    with pytest.raises(ValueError):
        Task("t", _noop, timeout=0)
    with pytest.raises(ValueError):
        Task("t", _noop, timeout=-1)
    with pytest.raises(ValueError):
        Task("t", _noop, timeout="5")
    with pytest.raises(ValueError):
        Task("t", _noop, timeout=True)
    assert Task("t", _noop, timeout=0.5).timeout == 0.5
    assert Task("t", _noop).timeout is None


def test_max_workers_validation():
    with pytest.raises(ValueError):
        WorkflowRunner(max_workers=0)
    with pytest.raises(ValueError):
        WorkflowRunner(max_workers=-3)
    assert WorkflowRunner()._max_workers == 1


# ----------------------------------------------------------------------
# Backwards compatibility
# ----------------------------------------------------------------------


def test_task_result_attempts_defaults_to_one():
    res = TaskResult(task_name="x", status=TaskStatus.COMPLETED, value=1, duration=0.2)
    assert res.attempts == 1


def test_sequential_runner_still_works_with_new_fields():
    tasks = [
        Task("a", _noop),
        Task("b", _noop, depends_on=("a",)),
    ]
    result = WorkflowRunner().run(tasks)
    assert result.succeeded is True
    assert result.get("a").attempts == 1
    assert result.get("b").attempts == 1


def test_skipped_tasks_record_zero_attempts():
    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("b", _noop, depends_on=("a",)),
    ]
    result = WorkflowRunner().run(tasks)
    assert result.get("a").status == TaskStatus.FAILED
    assert result.get("a").attempts == 1
    assert result.get("b").status == TaskStatus.SKIPPED
    assert result.get("b").attempts == 0


# ----------------------------------------------------------------------
# Parallel execution
# ----------------------------------------------------------------------


def _concurrency_probe(fn):
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()

    def probe(ctx):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            fn(ctx)
        finally:
            with lock:
                state["active"] -= 1

    return probe, state


def test_barrier_proves_full_concurrency():
    n = 4
    barrier = threading.Barrier(n, timeout=10)
    probe, state = _concurrency_probe(lambda ctx: barrier.wait())
    tasks = [Task(f"t{i}", probe) for i in range(n)]
    result = WorkflowRunner(max_workers=n).run(tasks)
    assert result.succeeded is True
    assert state["peak"] == n


def test_concurrency_never_exceeds_max_workers():
    n = 6
    # barrier(3) guarantees all three dispatched tasks have incremented the
    # counter before any of them can finish, so the peak is exactly the pool
    # size; the pool itself guarantees it can never go above.
    barrier = threading.Barrier(3, timeout=10)
    probe, state = _concurrency_probe(lambda ctx: barrier.wait())
    tasks = [Task(f"t{i}", probe) for i in range(n)]
    result = WorkflowRunner(max_workers=3).run(tasks)
    assert result.succeeded is True
    assert state["peak"] == 3


def test_parallel_speedup():
    def slow(ctx):
        time.sleep(0.4)
        return 1

    tasks = [Task(f"t{i}", slow) for i in range(4)]
    seq = WorkflowRunner(max_workers=1).run(tasks)
    par = WorkflowRunner(max_workers=8).run(tasks)
    assert seq.succeeded is True
    assert par.succeeded is True
    assert seq.duration >= 1.5
    # All four 0.4s sleeps overlap, so parallel should take well under half
    # of the sequential wall time (ratio keeps this robust on slow CI).
    assert par.duration < seq.duration * 0.7


def test_parallel_tasks_never_start_before_deps_complete():
    rng = random.Random(42)
    n = 20
    deps_map = {}
    for i in range(n):
        candidates = list(range(i))
        rng.shuffle(candidates)
        deps_map[i] = tuple(f"t{d}" for d in candidates[: rng.randint(0, 2)])

    def make_fn(index):
        def fn(ctx):
            # KeyError (-> FAILED) if a dependency has not completed first.
            for dep in deps_map[index]:
                ctx.get_result(dep)
            return f"t{index}"

        return fn

    tasks = [Task(f"t{i}", make_fn(i), depends_on=deps_map[i]) for i in range(n)]
    result = WorkflowRunner(max_workers=8).run(tasks)
    assert result.succeeded is True
    for i in range(n):
        assert result.get(f"t{i}").value == f"t{i}"


def test_parallel_results_visible_to_dependents():
    n = 12

    def make(i):
        def fn(ctx):
            time.sleep(0.01)
            ctx.set(f"key{i}", i * 10)
            return i

        return fn

    names = tuple(f"t{i}" for i in range(n))
    tasks = [Task(f"t{i}", make(i)) for i in range(n)]
    tasks.append(
        Task(
            "agg",
            lambda ctx: sum(ctx.get(f"key{i}") for i in range(n)),
            depends_on=names,
        )
    )
    result = WorkflowRunner(max_workers=6).run(tasks)
    assert result.succeeded is True
    assert result.get("agg").value == 10 * sum(range(n))


def test_thread_safety_of_context_stress():
    ctx = ExecutionContext()
    n_threads, n_ops = 8, 300
    errors: list[Exception] = []

    def writer(tid):
        try:
            for i in range(n_ops):
                ctx.set(f"k{tid}:{i}", i)
                assert ctx.get(f"k{tid}:{i}") == i
                ctx.set_result(f"r{tid}", i)
                assert ctx.get_result(f"r{tid}") == i
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(ctx.snapshot()) == n_threads * n_ops
    assert ctx.get_result("r7") in range(n_ops)


# ----------------------------------------------------------------------
# Retry policy
# ----------------------------------------------------------------------


def test_retry_counts_and_backoff_delays(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    calls: list[int] = []

    def flaky(ctx):
        calls.append(1)
        if len(calls) < 3:
            raise ValueError("boom")
        return "ok"

    task = Task(
        "flaky",
        flaky,
        retry_policy=RetryPolicy(max_retries=5, delay=1.0, backoff_factor=2.0),
    )
    result = WorkflowRunner().run([task])
    assert result.succeeded is True
    assert result.get("flaky").value == "ok"
    assert result.get("flaky").attempts == 3
    assert len(calls) == 3
    # delay * backoff^0, delay * backoff^1
    assert sleeps == [1.0, 2.0]


def test_retry_exhausted_fails_after_all_attempts():
    calls: list[int] = []
    retries: list[int] = []
    hooks = LifecycleHooks(on_task_retry=lambda t, attempt, err: retries.append(attempt))

    def always_fail(ctx):
        calls.append(1)
        raise RuntimeError("nope")

    task = Task("t", always_fail, retry_policy=RetryPolicy(max_retries=2, delay=0.0))
    result = WorkflowRunner(hooks=hooks).run([task])
    res = result.get("t")
    assert res.status == TaskStatus.FAILED
    assert res.attempts == 3
    assert len(calls) == 3
    assert isinstance(res.error, RuntimeError)
    assert retries == [1, 2]
    assert result.succeeded is False


def test_retry_on_filters_exceptions():
    calls: list[int] = []
    retries: list[str] = []
    hooks = LifecycleHooks(
        on_task_retry=lambda t, attempt, err: retries.append(type(err).__name__)
    )

    def two_stage(ctx):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("retryable")
        raise TypeError("fatal")

    task = Task(
        "t",
        two_stage,
        retry_policy=RetryPolicy(max_retries=5, retry_on=(ValueError,)),
    )
    result = WorkflowRunner(hooks=hooks).run([task])
    res = result.get("t")
    assert res.status == TaskStatus.FAILED
    assert res.attempts == 2
    assert isinstance(res.error, TypeError)
    assert retries == ["ValueError"]
    assert len(calls) == 2


def test_no_retry_when_exception_not_in_retry_on():
    calls: list[int] = []

    def fail(ctx):
        calls.append(1)
        raise KeyError("x")

    task = Task(
        "t",
        fail,
        retry_policy=RetryPolicy(max_retries=5, retry_on=(ValueError,)),
    )
    result = WorkflowRunner().run([task])
    assert result.get("t").status == TaskStatus.FAILED
    assert result.get("t").attempts == 1
    assert len(calls) == 1


def test_default_retry_on_catches_any_exception():
    calls: list[int] = []

    def fail(ctx):
        calls.append(1)
        raise RuntimeError("anything")

    task = Task("t", fail, retry_policy=RetryPolicy(max_retries=1))
    result = WorkflowRunner().run([task])
    assert result.get("t").attempts == 2
    assert len(calls) == 2


def test_no_policy_means_single_attempt():
    calls: list[int] = []

    def fail(ctx):
        calls.append(1)
        raise RuntimeError

    result = WorkflowRunner().run([Task("t", fail)])
    res = result.get("t")
    assert res.status == TaskStatus.FAILED
    assert res.attempts == 1
    assert len(calls) == 1
    assert result.succeeded is False


def test_retry_policy_with_zero_retries_never_sleeps(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    def fail(ctx):
        raise ValueError

    task = Task("t", fail, retry_policy=RetryPolicy(max_retries=0, delay=1.0))
    result = WorkflowRunner().run([task])
    assert result.get("t").attempts == 1
    assert sleeps == []


# ----------------------------------------------------------------------
# Timeouts
# ----------------------------------------------------------------------


def test_timeout_sets_timed_out_status():
    stop = threading.Event()

    def hang(ctx):
        stop.wait(2.0)
        return "late"

    failed_hooks: list[str] = []
    hooks = LifecycleHooks(
        on_task_fail=lambda t, err: failed_hooks.append(type(err).__name__)
    )
    task = Task("hang", hang, timeout=0.1)
    result = WorkflowRunner(hooks=hooks).run([task])
    res = result.get("hang")
    assert res.status == TaskStatus.TIMED_OUT
    assert isinstance(res.error, TaskTimeoutError)
    assert res.attempts == 1
    assert failed_hooks == ["TaskTimeoutError"]
    assert result.succeeded is False
    stop.set()


def test_timeout_is_retried_when_policy_allows(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    stop = threading.Event()
    retries: list[tuple[int, str]] = []
    hooks = LifecycleHooks(
        on_task_retry=lambda t, attempt, err: retries.append((attempt, type(err).__name__))
    )

    def hang(ctx):
        stop.wait(2.0)

    task = Task(
        "hang",
        hang,
        timeout=0.05,
        retry_policy=RetryPolicy(max_retries=2, delay=0.1, backoff_factor=2.0),
    )
    result = WorkflowRunner(hooks=hooks).run([task])
    res = result.get("hang")
    assert res.status == TaskStatus.TIMED_OUT
    assert res.attempts == 3
    assert isinstance(res.error, TaskTimeoutError)
    assert retries == [(1, "TaskTimeoutError"), (2, "TaskTimeoutError")]
    assert sleeps == [0.1, 0.2]
    stop.set()


def test_timeout_not_retried_when_retry_on_excludes_it(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    stop = threading.Event()

    def hang(ctx):
        stop.wait(2.0)

    task = Task(
        "hang",
        hang,
        timeout=0.05,
        retry_policy=RetryPolicy(max_retries=3, retry_on=(ValueError,)),
    )
    result = WorkflowRunner().run([task])
    res = result.get("hang")
    assert res.status == TaskStatus.TIMED_OUT
    assert res.attempts == 1
    assert sleeps == []
    stop.set()


def test_timeout_explicit_retry_on_task_timeout_error(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    stop = threading.Event()
    calls: list[int] = []

    def hang(ctx):
        calls.append(1)
        stop.wait(2.0)

    task = Task(
        "hang",
        hang,
        timeout=0.05,
        retry_policy=RetryPolicy(max_retries=1, retry_on=(TaskTimeoutError,)),
    )
    result = WorkflowRunner().run([task])
    res = result.get("hang")
    assert res.status == TaskStatus.TIMED_OUT
    assert res.attempts == 2
    assert len(calls) == 2
    stop.set()


def test_timeout_success_on_later_attempt(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    stop = threading.Event()
    calls: list[int] = []

    def slow_then_fast(ctx):
        calls.append(1)
        if len(calls) == 1:
            stop.wait(2.0)
        return "fast"

    task = Task(
        "t",
        slow_then_fast,
        timeout=0.05,
        retry_policy=RetryPolicy(max_retries=1),
    )
    result = WorkflowRunner().run([task])
    res = result.get("t")
    assert res.status == TaskStatus.COMPLETED
    assert res.value == "fast"
    assert res.attempts == 2
    stop.set()


def test_timeout_skips_downstream_tasks():
    stop = threading.Event()

    def hang(ctx):
        stop.wait(2.0)

    tasks = [
        Task("hang", hang, timeout=0.1),
        Task("child", _noop, depends_on=("hang",)),
    ]
    result = WorkflowRunner().run(tasks)
    assert result.get("hang").status == TaskStatus.TIMED_OUT
    assert result.get("child").status == TaskStatus.SKIPPED
    assert result.get("child").attempts == 0
    stop.set()


def test_fast_task_not_marked_timed_out():
    def quick(ctx):
        return "done"

    task = Task("quick", quick, timeout=5.0)
    result = WorkflowRunner().run([task])
    assert result.get("quick").status == TaskStatus.COMPLETED
    assert result.get("quick").value == "done"


# ----------------------------------------------------------------------
# Failure propagation: fail-fast vs continue_on_error
# ----------------------------------------------------------------------


def test_fail_fast_parallel_skips_unstarted_records_running():
    def boom(ctx):
        raise RuntimeError("boom")

    def slow_ok(ctx):
        time.sleep(0.5)
        return 99

    failed_hooks: list[str] = []
    hooks = LifecycleHooks(on_task_fail=lambda t, err: failed_hooks.append(t.name))
    tasks = [
        Task("fast_fail", boom),
        Task("slow_ok", slow_ok),
        Task("never", lambda ctx: 1),
    ]
    result = WorkflowRunner(max_workers=2, hooks=hooks).run(tasks)
    assert result.get("fast_fail").status == TaskStatus.FAILED
    # slow_ok was already running when fast_fail died; its result is recorded.
    assert result.get("slow_ok").status == TaskStatus.COMPLETED
    assert result.get("slow_ok").value == 99
    # never was not started before the failure -> skipped
    assert result.get("never").status == TaskStatus.SKIPPED
    assert result.get("never").attempts == 0
    assert failed_hooks == ["fast_fail"]
    assert result.succeeded is False


def _propagation_tasks():
    def boom(ctx):
        raise RuntimeError("boom")

    return [
        Task("a", boom),
        Task("b", lambda ctx: 1, depends_on=("a",)),
        Task("c", lambda ctx: 2),
        Task("d", lambda ctx: ctx.get_result("c") + 1, depends_on=("c",)),
        Task("e", lambda ctx: 3, depends_on=("b",)),
    ]


@pytest.mark.parametrize("max_workers", [1, 4])
def test_continue_on_error_runs_independent_branches(max_workers):
    tasks = _propagation_tasks()
    result = WorkflowRunner(max_workers=max_workers).run(
        tasks, continue_on_error=True
    )
    assert result.get("a").status == TaskStatus.FAILED
    # direct + transitive dependents of the failure are skipped
    assert result.get("b").status == TaskStatus.SKIPPED
    assert result.get("b").attempts == 0
    assert result.get("e").status == TaskStatus.SKIPPED
    assert result.get("e").attempts == 0
    # independent branch ran to completion
    assert result.get("c").status == TaskStatus.COMPLETED
    assert result.get("d").status == TaskStatus.COMPLETED
    assert result.get("d").value == 3
    assert result.succeeded is False


def test_fail_fast_sequential_skips_everything_unstarted():
    tasks = _propagation_tasks()
    result = WorkflowRunner(max_workers=1).run(tasks)
    assert result.get("a").status == TaskStatus.FAILED
    assert result.get("b").status == TaskStatus.SKIPPED
    # even the independent branch does not start in fail-fast mode
    assert result.get("c").status == TaskStatus.SKIPPED
    assert result.get("d").status == TaskStatus.SKIPPED
    assert result.get("e").status == TaskStatus.SKIPPED
    for name in ("b", "c", "d", "e"):
        assert result.get(name).attempts == 0
    assert result.succeeded is False


def test_fail_fast_parallel_records_running_independent_branch():
    tasks = _propagation_tasks()
    result = WorkflowRunner(max_workers=4).run(tasks)
    assert result.get("a").status == TaskStatus.FAILED
    # c was dispatched alongside a before the failure, so it is recorded
    assert result.get("c").status == TaskStatus.COMPLETED
    # b, d, e never started -> skipped
    assert result.get("b").status == TaskStatus.SKIPPED
    assert result.get("d").status == TaskStatus.SKIPPED
    assert result.get("e").status == TaskStatus.SKIPPED
    for name in ("b", "d", "e"):
        assert result.get(name).attempts == 0
    assert result.succeeded is False


def test_continue_on_error_multiple_failures():
    def boom(ctx):
        raise RuntimeError("boom")

    tasks = [
        Task("a", boom),
        Task("b", _noop, depends_on=("a",)),
        Task("c", boom),
        Task("d", _noop, depends_on=("c",)),
        Task("ok", lambda ctx: 9),
    ]
    result = WorkflowRunner(max_workers=4).run(tasks, continue_on_error=True)
    assert result.get("a").status == TaskStatus.FAILED
    assert result.get("c").status == TaskStatus.FAILED
    assert result.get("b").status == TaskStatus.SKIPPED
    assert result.get("d").status == TaskStatus.SKIPPED
    assert result.get("ok").status == TaskStatus.COMPLETED
    assert result.get("ok").value == 9
    assert result.succeeded is False


def test_continue_on_error_all_complete_means_success():
    tasks = [Task("a", lambda ctx: 1), Task("b", lambda ctx: 2)]
    result = WorkflowRunner(max_workers=2).run(tasks, continue_on_error=True)
    assert result.succeeded is True


def test_timed_out_task_propagates_like_failure():
    stop = threading.Event()

    def hang(ctx):
        stop.wait(2.0)

    def gate(ctx):
        time.sleep(0.3)
        return "gate"

    tasks = [
        Task("hang", hang, timeout=0.1),
        Task("child", _noop, depends_on=("hang",)),
        Task("gate", gate),
        Task("after_gate", lambda ctx: 5, depends_on=("gate",)),
    ]
    # fail-fast: hang times out while gate is running; after_gate never starts
    fail_fast = WorkflowRunner(max_workers=2).run(tasks)
    assert fail_fast.get("hang").status == TaskStatus.TIMED_OUT
    assert fail_fast.get("child").status == TaskStatus.SKIPPED
    assert fail_fast.get("gate").status == TaskStatus.COMPLETED
    assert fail_fast.get("after_gate").status == TaskStatus.SKIPPED
    assert fail_fast.get("after_gate").attempts == 0

    # continue_on_error: the gate branch runs to completion
    continued = WorkflowRunner(max_workers=2).run(tasks, continue_on_error=True)
    assert continued.get("hang").status == TaskStatus.TIMED_OUT
    assert continued.get("child").status == TaskStatus.SKIPPED
    assert continued.get("gate").status == TaskStatus.COMPLETED
    assert continued.get("after_gate").status == TaskStatus.COMPLETED
    assert continued.get("after_gate").value == 5
    stop.set()
