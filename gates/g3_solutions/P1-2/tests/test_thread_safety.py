import threading
import time

from taskflow import ExecutionContext, Task, WorkflowRunner


def test_context_concurrent_writes_are_not_lost():
    ctx = ExecutionContext()
    num_threads = 8
    iterations = 500

    def worker(idx):
        key = f"key-{idx}"
        for i in range(iterations):
            ctx.set(key, i)
            assert ctx.get(key) is not None
            assert ctx.has(key)
            ctx.snapshot()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Every thread's final write must be visible with the right value.
    for idx in range(num_threads):
        assert ctx.get(f"key-{idx}") == iterations - 1
    snapshot = ctx.snapshot()
    assert len(snapshot) == num_threads
    for idx in range(num_threads):
        assert snapshot[f"key-{idx}"] == iterations - 1


def test_context_concurrent_mixed_operations():
    ctx = ExecutionContext({"seed": 0})
    errors: list[BaseException] = []
    num_threads = 8

    def writer(idx):
        try:
            for i in range(300):
                ctx.set(f"w-{idx}", i)
                if ctx.has(f"w-{idx}"):
                    ctx.get(f"w-{idx}")
                ctx.get("missing", default=f"fallback-{idx}")
                ctx.snapshot()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader(idx):
        try:
            for _ in range(300):
                ctx.get("seed", default=None)
                if ctx.has("seed"):
                    ctx.get("seed")
                try:
                    ctx.get_result("nope")
                except KeyError:
                    pass
                ctx.snapshot()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = (
        [threading.Thread(target=writer, args=(i,)) for i in range(num_threads // 2)]
        + [threading.Thread(target=reader, args=(i,)) for i in range(num_threads // 2)]
    )
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    for i in range(num_threads // 2):
        assert ctx.get(f"w-{i}") == 299
    assert ctx.get("seed") == 0


def test_context_results_thread_safe():
    ctx = ExecutionContext()
    errors: list[BaseException] = []

    def set_result_worker(idx):
        try:
            for i in range(200):
                ctx.set_result(f"task-{idx}", i)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def get_result_worker(idx):
        try:
            for _ in range(200):
                try:
                    ctx.get_result(f"task-{idx}")
                except KeyError:
                    pass
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = (
        [threading.Thread(target=set_result_worker, args=(i,)) for i in range(4)]
        + [threading.Thread(target=get_result_worker, args=(i,)) for i in range(4)]
    )
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    for i in range(4):
        assert ctx.get_result(f"task-{i}") == 199


def test_parallel_workflow_with_shared_context():
    num_producers = 8

    def make_producer(idx):
        def fn(ctx):
            time.sleep(0.01)
            ctx.set(f"shared-{idx}", idx * 10)
            return idx

        return fn

    def aggregator(ctx):
        total = sum(ctx.get(f"shared-{i}") for i in range(num_producers))
        results = [ctx.get_result(f"p{i}") for i in range(num_producers)]
        return (total, results)

    names = [f"p{i}" for i in range(num_producers)]
    tasks = [Task(name, make_producer(i)) for i, name in enumerate(names)]
    tasks.append(Task("agg", aggregator, depends_on=tuple(names)))

    result = WorkflowRunner(max_workers=8).run(tasks)

    assert result.succeeded is True
    expected_total = sum(i * 10 for i in range(num_producers))
    assert result.get("agg").value == (expected_total, list(range(num_producers)))


def test_heavily_parallel_workflow_is_consistent():
    """Stress: many independent tasks mutating a shared counter's context keys."""
    num_tasks = 32

    def make_fn(idx):
        def fn(ctx):
            # Small sleep to force real interleaving.
            time.sleep(0.001)
            for _ in range(50):
                ctx.set(f"k{idx}", idx)
                assert ctx.get(f"k{idx}") == idx
            return idx

        return fn

    tasks = [Task(f"t{i}", make_fn(i)) for i in range(num_tasks)]
    result = WorkflowRunner(max_workers=16).run(tasks)

    assert result.succeeded is True
    assert len(result.results) == num_tasks
