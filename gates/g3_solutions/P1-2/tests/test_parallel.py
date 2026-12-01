import threading
import time

import pytest

from taskflow import (
    LifecycleHooks,
    Task,
    TaskStatus,
    WorkflowRunner,
)


def test_runner_rejects_zero_workers():
    with pytest.raises(ValueError):
        WorkflowRunner(max_workers=0)


def test_runner_rejects_negative_workers():
    with pytest.raises(ValueError):
        WorkflowRunner(max_workers=-3)


def test_default_runner_runs_sequentially():
    result = WorkflowRunner().run([Task("a", lambda ctx: 1)])
    assert result.get("a").status is TaskStatus.COMPLETED


def test_parallel_speedup():
    def make_fn(delay):
        def fn(ctx):
            time.sleep(delay)
            return "done"

        return fn

    tasks = [Task(f"t{i}", make_fn(0.3)) for i in range(4)]

    start = time.monotonic()
    result = WorkflowRunner(max_workers=4).run(tasks)
    elapsed = time.monotonic() - start

    assert result.succeeded is True
    # Sequentially this takes >= 1.2s; with 4 workers it takes ~0.3s.
    assert elapsed < 0.9


def test_max_concurrency_is_bounded_by_max_workers():
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def make_fn():
        def fn(ctx):
            with lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.2)
            with lock:
                state["active"] -= 1
            return None

        return fn

    tasks = [Task(f"t{i}", make_fn()) for i in range(4)]
    result = WorkflowRunner(max_workers=2).run(tasks)

    assert result.succeeded is True
    assert state["max_active"] == 2


def test_sequential_mode_never_overlaps():
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def make_fn():
        def fn(ctx):
            with lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.05)
            with lock:
                state["active"] -= 1
            return None

        return fn

    tasks = [Task(f"t{i}", make_fn()) for i in range(3)]
    result = WorkflowRunner(max_workers=1).run(tasks)

    assert result.succeeded is True
    assert state["max_active"] == 1


def test_tasks_never_start_before_dependencies_complete():
    events: dict[str, list[float]] = {}

    def make_fn(name):
        def fn(ctx):
            events[name] = [time.monotonic(), None]
            time.sleep(0.02)
            events[name][1] = time.monotonic()
            return name

        return fn

    # Run the same layered DAG several times to catch scheduling races.
    for _ in range(5):
        events.clear()
        tasks = [
            Task("a", make_fn("a")),
            Task("b", make_fn("b"), depends_on=("a",)),
            Task("c", make_fn("c"), depends_on=("a",)),
            Task("d", make_fn("d"), depends_on=("b", "c")),
            Task("e", make_fn("e"), depends_on=("d",)),
        ]
        result = WorkflowRunner(max_workers=8).run(tasks)
        assert result.succeeded is True
        assert events["a"][1] <= events["b"][0]
        assert events["a"][1] <= events["c"][0]
        assert events["b"][1] <= events["d"][0]
        assert events["c"][1] <= events["d"][0]
        assert events["d"][1] <= events["e"][0]


def test_dependents_see_dependency_results_in_parallel():
    def writer(value):
        def fn(ctx):
            time.sleep(0.01)
            return value

        return fn

    def aggregator(ctx):
        return {ctx.get_result(n) for n in ("a", "b", "c", "d")}

    tasks = [
        Task("a", writer("A")),
        Task("b", writer("B")),
        Task("c", writer("C")),
        Task("d", writer("D")),
        Task("aggregator", aggregator, depends_on=("a", "b", "c", "d")),
    ]
    result = WorkflowRunner(max_workers=4).run(tasks)

    assert result.succeeded is True
    assert result.get("aggregator").value == {"A", "B", "C", "D"}


def test_empty_workflow_succeeds():
    result = WorkflowRunner(max_workers=3).run([])
    assert result.succeeded is True
    assert result.results == {}


def test_on_task_start_called_once_per_task_in_parallel():
    lock = threading.Lock()
    starts: list[str] = []

    def on_start(task):
        with lock:
            starts.append(task.name)

    def make_fn():
        def fn(ctx):
            time.sleep(0.01)
            return None

        return fn

    hooks = LifecycleHooks(on_task_start=on_start)
    tasks = [Task(f"t{i}", make_fn()) for i in range(4)]
    result = WorkflowRunner(hooks=hooks, max_workers=4).run(tasks)

    assert result.succeeded is True
    assert sorted(starts) == ["t0", "t1", "t2", "t3"]
