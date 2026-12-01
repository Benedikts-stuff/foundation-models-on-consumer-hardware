"""The Spreadsheet: dependency graph, incremental recomputation, cycles."""

from __future__ import annotations

import sys
from typing import Optional

from .ast_nodes import Node, dependencies_of, size_of
from .errors import CellError, CYCLE, FormulaError, VALUE
from .evaluator import Evaluator, RangeValue
from .parser import parse_formula
from .refs import normalize_ref

_UNSET = object()


class _Cell:
    __slots__ = ("raw", "ast", "deps", "parse_error", "value", "ast_size")

    def __init__(self, raw: object):
        self.raw = raw  # stored literal, formula text, or None
        self.ast: Optional[Node] = None
        self.deps: frozenset = frozenset()  # expanded direct dependencies
        self.parse_error: Optional[str] = None
        self.value: object = _UNSET
        self.ast_size = 0  # number of AST nodes (0 for non-formulas)


class Spreadsheet:
    """A reactive spreadsheet formula engine."""

    def __init__(self) -> None:
        self._cells: dict[str, _Cell] = {}
        # ref -> set of refs that directly depend on it (edges of the graph)
        self._dependents: dict[str, set[str]] = {}

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def set_cell(self, ref: str, raw: "int | float | bool | str | None") -> None:
        """Set a cell to a literal value or a formula (a string starting with ``=``).

        ``None`` clears the cell.  Invalid references raise ``ValueError``.
        All affected dependent cells are recalculated.
        """
        key = normalize_ref(ref)
        if raw is None:
            self.clear_cell(key)
            return

        cell = self._cells.get(key)
        old_deps = cell.deps if cell is not None else frozenset()

        if isinstance(raw, str) and raw.startswith("="):
            cell = self._cells.setdefault(key, _Cell(raw))
            cell.raw = raw
            try:
                ast = parse_formula(raw)
                cell.ast = ast
                cell.deps = frozenset(dependencies_of(ast))
                cell.ast_size = size_of(ast)
                cell.parse_error = None
            except FormulaError as exc:
                cell.ast = None
                cell.deps = frozenset()
                cell.ast_size = 0
                cell.parse_error = exc.code
            new_deps = cell.deps
        else:
            if not isinstance(raw, (bool, int, float, str)):
                raise TypeError(
                    "cell values must be int, float, bool, str or None, "
                    f"got {type(raw).__name__}"
                )
            cell = self._cells.setdefault(key, _Cell(raw))
            cell.raw = raw
            cell.ast = None
            cell.deps = frozenset()
            cell.ast_size = 0
            cell.parse_error = None
            new_deps = frozenset()

        self._update_edges(key, old_deps, new_deps)
        self._recompute(key)

    def clear_cell(self, ref: str) -> None:
        """Remove a cell and recalculate its dependents."""
        key = normalize_ref(ref)
        cell = self._cells.pop(key, None)
        if cell is None:
            return
        self._update_edges(key, cell.deps, frozenset())
        self._recompute(key)

    def get_value(self, ref: str) -> "int | float | bool | str | None | CellError":
        """Current evaluated value of the cell (None if unset/empty)."""
        key = normalize_ref(ref)
        cell = self._cells.get(key)
        if cell is None:
            return None
        if cell.value is _UNSET:  # defensive; recomputation always fills it
            self._recompute(key)
        return cell.value

    def get_formula(self, ref: str) -> "int | float | bool | str | None":
        """The raw input stored in the cell (None if unset/empty)."""
        key = normalize_ref(ref)
        cell = self._cells.get(key)
        return cell.raw if cell is not None else None

    def get_dependencies(self, ref: str) -> set[str]:
        """Normalized refs this cell directly depends on (ranges expanded)."""
        key = normalize_ref(ref)
        cell = self._cells.get(key)
        return set(cell.deps) if cell is not None else set()

    def get_dependents(self, ref: str) -> set[str]:
        """Normalized refs that directly depend on this cell."""
        key = normalize_ref(ref)
        return set(self._dependents.get(key, ()))

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _update_edges(self, key: str, old_deps: frozenset, new_deps: frozenset) -> None:
        for dep in old_deps - new_deps:
            targets = self._dependents.get(dep)
            if targets is not None:
                targets.discard(key)
                if not targets:
                    del self._dependents[dep]
        for dep in new_deps - old_deps:
            self._dependents.setdefault(dep, set()).add(key)

    def _transitive_dependents(self, key: str) -> set[str]:
        seen: set[str] = set()
        stack = [key]
        while stack:
            current = stack.pop()
            for dependent in self._dependents.get(current, ()):
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen

    def _recompute(self, key: str) -> None:
        """Recompute ``key`` and everything that (transitively) depends on it.

        Affected cells are evaluated dependencies-first (see
        ``_evaluation_order``) so that every reference during evaluation
        finds an already computed neighbour and recursion stays shallow,
        no matter how long the dependency chains are.  Cells that are part
        of a dependency cycle cannot be ordered and are evaluated
        afterwards; evaluation is demand-driven with a visiting set, so any
        cycle on the actual evaluation path yields #CYCLE! for the cells
        involved.  Unaffected cells keep their cached values: their
        dependency closures did not change, so the cached values are still
        correct (including any #CYCLE! values, since breaking a cycle always
        affects every cell that can see it).
        """
        affected = self._transitive_dependents(key)
        affected.add(key)

        memo: dict[str, object] = {}
        visiting: set[str] = set()

        def compute(ref: str) -> object:
            if ref in memo:
                return memo[ref]
            cell = self._cells.get(ref)
            if cell is None:
                memo[ref] = None
                return None
            if cell.ast is None:
                # Literal, or a formula that failed to parse.
                value = CellError(cell.parse_error) if cell.parse_error else cell.raw
                memo[ref] = value
                cell.value = value
                return value
            if ref not in affected and cell.value is not _UNSET:
                # Outside the changed closure: the cached value is still
                # valid.  Using it instead of re-evaluating the cell's
                # possibly deep unchanged closure keeps recursion shallow.
                memo[ref] = cell.value
                return cell.value
            if ref in visiting:
                # A reference on the current evaluation path: real cycle.
                # Deliberately not memoized.
                return CellError(CYCLE)
            visiting.add(ref)
            try:
                evaluator = Evaluator(compute)
                value = evaluator.evaluate(cell.ast)
            finally:
                visiting.discard(ref)
            if isinstance(value, RangeValue):
                # A bare range is not a valid cell value.
                value = CellError(VALUE)
            memo[ref] = value
            cell.value = value
            return value

        # Worst-case recursion depth of this pass: every formula cell on
        # the evaluation path contributes one ``compute`` frame plus its
        # AST, which evaluates ~2 frames per node along the deepest branch
        # (cycle cells cannot be ordered away, so sum over all affected
        # formula cells, a superset of any single path).  The
        # interpreter's C-stack guard still protects the process against a
        # real overflow.
        old_limit = sys.getrecursionlimit()
        ast_total = sum(
            self._cells[ref].ast_size for ref in affected if ref in self._cells
        )
        needed = 512 + 2 * len(affected) + 4 * ast_total
        if needed > old_limit:
            sys.setrecursionlimit(needed)
        try:
            for ref in self._evaluation_order(affected):
                compute(ref)
        finally:
            if needed > old_limit:
                sys.setrecursionlimit(old_limit)

    def _evaluation_order(self, affected: set[str]) -> list[str]:
        """Order affected cells so that dependencies come before their
        dependents, where the graph allows (Kahn's algorithm).

        Only formula cells need ordering: literals, parse errors and empty
        cells evaluate in constant depth.  Cells that are part of, or
        (transitively) depend on, a dependency cycle never reach zero
        indegree; they are appended afterwards in arbitrary order and
        resolved through the evaluation-time visiting set.
        """
        formula_cells = {
            ref
            for ref in affected
            if (cell := self._cells.get(ref)) is not None and cell.ast is not None
        }
        indegree = {
            ref: sum(1 for dep in self._cells[ref].deps if dep in formula_cells)
            for ref in formula_cells
        }
        order: list[str] = []
        frontier: list[str] = [ref for ref, degree in indegree.items() if degree == 0]
        while frontier:
            ref = frontier.pop()
            order.append(ref)
            for dependent in self._dependents.get(ref, ()):
                degree = indegree.get(dependent)
                if degree is not None:
                    degree -= 1
                    indegree[dependent] = degree
                    if degree == 0:
                        frontier.append(dependent)
        ordered = set(order)
        order.extend(ref for ref in affected if ref not in ordered)
        return order
