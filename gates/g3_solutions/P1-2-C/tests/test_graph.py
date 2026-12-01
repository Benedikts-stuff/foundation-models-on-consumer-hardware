import pytest

from taskflow import (
    CycleDetectedError,
    DuplicateTaskError,
    MissingDependencyError,
    Task,
    WorkflowGraph,
)


def _noop(ctx):
    return None


def test_topological_order():
    tasks = [
        Task("deploy", _noop, depends_on=("test",)),
        Task("build", _noop),
        Task("test", _noop, depends_on=("build",)),
    ]
    graph = WorkflowGraph(tasks)
    order = [t.name for t in graph.topological_order()]
    assert order == ["build", "test", "deploy"]


def test_duplicate_task_raises():
    with pytest.raises(DuplicateTaskError):
        WorkflowGraph([Task("a", _noop), Task("a", _noop)])


def test_missing_dependency_raises():
    with pytest.raises(MissingDependencyError):
        WorkflowGraph([Task("a", _noop, depends_on=("ghost",))])


def test_cycle_detection_raises():
    tasks = [
        Task("a", _noop, depends_on=("c",)),
        Task("b", _noop, depends_on=("a",)),
        Task("c", _noop, depends_on=("b",)),
    ]
    with pytest.raises(CycleDetectedError):
        WorkflowGraph(tasks)
