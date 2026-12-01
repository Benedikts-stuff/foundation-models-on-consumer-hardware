from taskflow import LifecycleHooks, Task, TaskStatus, WorkflowRunner


def test_sequential_workflow_execution():
    events: list[str] = []
    hooks = LifecycleHooks(
        on_task_start=lambda t: events.append(f"start:{t.name}"),
        on_task_complete=lambda t, r: events.append(f"done:{t.name}:{r.value}"),
    )

    tasks = [
        Task("fetch", lambda ctx: ctx.get("seed") * 2),
        Task("transform", lambda ctx: ctx.get_result("fetch") + 5, depends_on=("fetch",)),
        Task("save", lambda ctx: f"saved:{ctx.get_result('transform')}", depends_on=("transform",)),
    ]

    result = WorkflowRunner(hooks=hooks).run(tasks, initial_context={"seed": 10})
    assert result.succeeded is True
    assert result.get("fetch").value == 20
    assert result.get("transform").value == 25
    assert result.get("save").value == "saved:25"
    assert events == [
        "start:fetch",
        "done:fetch:20",
        "start:transform",
        "done:transform:25",
        "start:save",
        "done:save:saved:25",
    ]


def test_failure_skips_downstream_tasks():
    def boom(ctx):
        raise RuntimeError("boom")

    failed_hooks: list[str] = []
    hooks = LifecycleHooks(on_task_fail=lambda t, e: failed_hooks.append(t.name))

    tasks = [
        Task("step1", lambda ctx: 1),
        Task("step2", boom, depends_on=("step1",)),
        Task("step3", lambda ctx: 3, depends_on=("step2",)),
    ]

    result = WorkflowRunner(hooks=hooks).run(tasks)
    assert result.succeeded is False
    assert result.get("step1").status == TaskStatus.COMPLETED
    assert result.get("step2").status == TaskStatus.FAILED
    assert isinstance(result.get("step2").error, RuntimeError)
    assert result.get("step3").status == TaskStatus.SKIPPED
    assert failed_hooks == ["step2"]
