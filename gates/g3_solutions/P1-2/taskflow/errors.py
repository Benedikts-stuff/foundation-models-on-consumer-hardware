from __future__ import annotations


class TaskFlowError(Exception):
    """Base exception for all taskflow errors."""


class DuplicateTaskError(TaskFlowError):
    """Raised when two tasks share the same name."""


class MissingDependencyError(TaskFlowError):
    """Raised when a task depends on an unknown task name."""


class CycleDetectedError(TaskFlowError):
    """Raised when the task dependency graph contains a cycle."""


class TaskTimeoutError(TaskFlowError):
    """Raised when a task attempt exceeds its configured timeout."""
