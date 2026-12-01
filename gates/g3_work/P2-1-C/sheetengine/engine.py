"""The reactive spreadsheet engine: storage, dependency graph, recalculation."""

from collections import deque

from .ast import BinOp, Call, CellRef, Range, UnaryOp
from .cellref import expand_range, normalize_ref
from .evaluator import evaluate
from .errors import CellError, CYCLE, SYNTAX
from .parser import FormulaSyntaxError, parse_formula
from .tokenizer import TokenError


def _collect_refs(node, out: set[str]) -> set[str]:
    if isinstance(node, CellRef):
        out.add(node.ref)
    elif isinstance(node, Range):
        out.update(expand_range(node.start, node.end))
    elif isinstance(node, BinOp):
        _collect_refs(node.left, out)
        _collect_refs(node.right, out)
    elif isinstance(node, UnaryOp):
        _collect_refs(node.operand, out)
    elif isinstance(node, Call):
        for arg in node.args:
            _collect_refs(arg, out)
    return out


def _sccs(nodes, adj):
    """Iterative Tarjan strongly-connected-components; ``adj`` maps node -> iterable of deps."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    result: list[list[str]] = []
    counter = 0

    for start in nodes:
        if start in index:
            continue
        index[start] = lowlink[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        work = [(start, iter(adj.get(start, ())))]
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = lowlink[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(adj.get(nxt, ()))))
                    advanced = True
                    break
                if nxt in on_stack:
                    lowlink[node] = min(lowlink[node], index[nxt])
            if not advanced:
                work.pop()
                if work:
                    parent = work[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])
                if lowlink[node] == index[node]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        comp.append(w)
                        if w == node:
                            break
                    result.append(comp)
    return result


class Spreadsheet:
    """A reactive spreadsheet: setting a cell recomputes all affected dependents."""

    def __init__(self) -> None:
        self._raw: dict[str, int | float | bool | str] = {}
        self._formula: dict[str, object] = {}
        self._broken: set[str] = set()
        self._deps: dict[str, set[str]] = {}
        self._dependents: dict[str, set[str]] = {}
        self._values: dict[str, object] = {}

    # -- public API ---------------------------------------------------------

    def set_cell(self, ref: str, raw: int | float | bool | str | None) -> None:
        ref = normalize_ref(ref)
        if raw is None:
            self._drop(ref)
        elif isinstance(raw, str) and raw.startswith("="):
            self._store_formula(ref, raw)
        elif isinstance(raw, (int, float, str)):
            self._store_literal(ref, raw)
        else:
            raise TypeError(f"unsupported cell value type: {type(raw).__name__}")
        self._recompute()

    def clear_cell(self, ref: str) -> None:
        ref = normalize_ref(ref)
        self._drop(ref)
        self._recompute()

    def get_value(self, ref: str) -> int | float | bool | str | None | CellError:
        return self._values.get(normalize_ref(ref))

    def get_formula(self, ref: str) -> int | float | bool | str | None:
        return self._raw.get(normalize_ref(ref))

    def get_dependencies(self, ref: str) -> set[str]:
        ref = normalize_ref(ref)
        if ref in self._formula:
            return set(self._deps.get(ref, ()))
        return set()

    def get_dependents(self, ref: str) -> set[str]:
        return set(self._dependents.get(normalize_ref(ref), ()))

    # -- storage ------------------------------------------------------------

    def _remove_edges(self, ref: str) -> None:
        for dep in self._deps.pop(ref, ()):  # noqa: B039
            self._dependents.get(dep, set()).discard(ref)

    def _add_edges(self, ref: str, deps: set[str]) -> None:
        for dep in deps:
            self._dependents.setdefault(dep, set()).add(ref)

    def _store_literal(self, ref: str, value: int | float | bool | str) -> None:
        self._remove_edges(ref)
        self._raw[ref] = value
        self._formula.pop(ref, None)
        self._broken.discard(ref)

    def _store_formula(self, ref: str, raw: str) -> None:
        self._remove_edges(ref)
        self._raw[ref] = raw
        self._formula.pop(ref, None)
        self._broken.discard(ref)
        try:
            ast = parse_formula(raw[1:])
            deps = _collect_refs(ast, set())
        except (TokenError, FormulaSyntaxError, RecursionError):
            # Pathological formulas (e.g. unbounded nesting) are stored as
            # broken cells instead of crashing the engine.
            self._broken.add(ref)
            return
        self._formula[ref] = ast
        self._deps[ref] = deps
        self._add_edges(ref, deps)

    def _drop(self, ref: str) -> None:
        if ref not in self._raw:
            return
        self._remove_edges(ref)
        del self._raw[ref]
        self._formula.pop(ref, None)
        self._broken.discard(ref)

    # -- recalculation ------------------------------------------------------

    def _recompute(self) -> None:
        formula_cells = {r for r in self._raw if r in self._formula}
        cell_set = formula_cells | self._broken
        cells = list(cell_set)
        adj = {r: [d for d in self._deps.get(r, ()) if d in cell_set] for r in cells}

        in_cycle: set[str] = set()
        for comp in _sccs(cells, adj):
            if len(comp) > 1:
                in_cycle.update(comp)
            elif comp[0] in adj.get(comp[0], ()):
                in_cycle.add(comp[0])

        order = self._topological_order(cells, adj)

        values: dict[str, object] = {}

        def read(ref: str):
            if ref in values:
                return values[ref]
            if ref in self._broken:
                return CellError(SYNTAX)
            return self._raw.get(ref)

        for cell in order:
            if cell in in_cycle:
                values[cell] = CellError(CYCLE)
            elif cell in self._broken:
                values[cell] = CellError(SYNTAX)
            else:
                values[cell] = evaluate(self._formula[cell], read)

        for ref, raw in self._raw.items():
            if ref not in values:
                values[ref] = raw
        self._values = values

    @staticmethod
    def _topological_order(cells, adj):
        """Cells ordered so that every cell's formula dependencies come first.

        ``adj`` maps a cell to the cells it depends on.  Edges run from a
        dependency to its dependents, so Kahn's algorithm starts at cells
        with no dependencies.
        """
        sccs = _sccs(cells, adj)
        scc_id = {c: i for i, comp in enumerate(sccs) for c in comp}
        n = len(sccs)
        dependents: list[set[int]] = [set() for _ in range(n)]
        indeg = [0] * n
        for cell in cells:
            for dep in adj[cell]:
                a, b = scc_id[cell], scc_id[dep]
                if a != b and a not in dependents[b]:
                    dependents[b].add(a)
                    indeg[a] += 1
        queue = deque(i for i in range(n) if indeg[i] == 0)
        order: list[str] = []
        seen = 0
        while queue:
            i = queue.popleft()
            seen += 1
            for c in sccs[i]:
                order.append(c)
            for j in dependents[i]:
                indeg[j] -= 1
                if indeg[j] == 0:
                    queue.append(j)
        # Defensive: the condensation graph is a DAG, so every component is
        # reached; append anything left over (cannot happen) to stay total.
        if seen < n:
            placed = set(order)
            for comp in sccs:
                for c in comp:
                    if c not in placed:
                        order.append(c)
                        placed.add(c)
        return order
