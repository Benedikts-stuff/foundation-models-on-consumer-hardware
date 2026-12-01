"""AST node types for sheetengine formulas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union


class Node:
    """Base class for all AST nodes."""


@dataclass(frozen=True)
class NumberNode(Node):
    value: Union[int, float]


@dataclass(frozen=True)
class StringNode(Node):
    value: str


@dataclass(frozen=True)
class BoolNode(Node):
    value: bool


@dataclass(frozen=True)
class RefNode(Node):
    ref: str  # normalized, e.g. "A1"


@dataclass(frozen=True)
class RangeNode(Node):
    min_col: int
    min_row: int
    max_col: int
    max_row: int


@dataclass(frozen=True)
class UnaryNode(Node):
    op: str  # "+" or "-"
    operand: Node


@dataclass(frozen=True)
class BinaryNode(Node):
    op: str  # + - * / ^ = <> < <= > >=
    left: Node
    right: Node


@dataclass(frozen=True)
class FuncNode(Node):
    name: str  # upper-case, e.g. "SUM"
    args: list[Node] = field(default_factory=list)


def size_of(node: Node) -> int:
    """Number of nodes in the AST.

    Iterative, so it is safe even when the recursion limit is low.
    """
    count = 0
    stack = [node]
    while stack:
        n = stack.pop()
        count += 1
        if isinstance(n, UnaryNode):
            stack.append(n.operand)
        elif isinstance(n, BinaryNode):
            stack.append(n.left)
            stack.append(n.right)
        elif isinstance(n, FuncNode):
            stack.extend(n.args)
    return count


def dependencies_of(node: Node) -> set[str]:
    """Collect the normalized cell references a formula directly depends on.

    Ranges are expanded into every cell they cover.
    """
    deps: set[str] = set()

    def visit(n: Node) -> None:
        if isinstance(n, NumberNode) or isinstance(n, StringNode) or isinstance(n, BoolNode):
            return
        if isinstance(n, RefNode):
            deps.add(n.ref)
            return
        if isinstance(n, RangeNode):
            from .refs import expand_range

            deps.update(expand_range(n.min_col, n.min_row, n.max_col, n.max_row))
            return
        if isinstance(n, UnaryNode):
            visit(n.operand)
            return
        if isinstance(n, BinaryNode):
            visit(n.left)
            visit(n.right)
            return
        if isinstance(n, FuncNode):
            for arg in n.args:
                visit(arg)
            return
        raise TypeError(f"unknown AST node: {n!r}")

    visit(node)
    return deps
