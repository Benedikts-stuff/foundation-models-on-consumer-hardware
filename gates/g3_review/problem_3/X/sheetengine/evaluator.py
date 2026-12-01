"""AST evaluation: values, type coercion, operators and built-in functions.

Value model
-----------
* numbers: ``int`` / ``float`` (booleans are *not* numbers in this engine)
* strings: ``str``
* booleans: ``bool``
* empty: ``None`` (counts as ``0`` in numeric arithmetic, ``""`` in CONCAT)
* errors: :class:`~sheetengine.errors.CellError` (propagate through any
  non-short-circuited evaluation)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext
from typing import Callable

from .ast_nodes import (
    BinaryNode,
    BoolNode,
    FuncNode,
    Node,
    NumberNode,
    RangeNode,
    RefNode,
    StringNode,
    UnaryNode,
)
from .errors import CellError, DIV_BY_ZERO, VALUE
from .refs import expand_range

CellReader = Callable[[str], object]


@dataclass(frozen=True)
class RangeValue:
    """An evaluated range: the cell values in row-major order."""

    values: tuple


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def as_number(value: object) -> object:
    """Coerce to a number in an arithmetic context.

    ``None`` (empty) becomes ``0``; strings and booleans are type mismatches.
    Must not be called with ``CellError`` values (callers propagate those).
    """
    if value is None:
        return 0
    if is_number(value):
        return value
    return CellError(VALUE)


def to_text(value: object) -> str:
    """Render a value as text for CONCAT.  Must not receive CellError."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return str(value)
    if isinstance(value, str):
        return value
    return str(value)


def truth_value(value: object) -> object:
    """Boolean interpretation of a value for IF conditions.

    Returns a bool, or a CellError for strings.
    """
    if isinstance(value, CellError):
        return value
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if is_number(value):
        return value != 0
    return CellError(VALUE)


class Evaluator:
    """Evaluates a formula AST against a cell-reader callback.

    ``read_cell(ref)`` must return the current value of the referenced cell
    (``None`` when empty), including any CellError it holds.  Cycle
    detection is the caller's responsibility (the engine drives it).
    """

    def __init__(self, read_cell: CellReader):
        self.read_cell = read_cell

    # ------------------------------------------------------------------
    def evaluate(self, node: Node) -> object:
        if isinstance(node, NumberNode):
            return node.value
        if isinstance(node, StringNode):
            return node.value
        if isinstance(node, BoolNode):
            return node.value
        if isinstance(node, RefNode):
            return self.read_cell(node.ref)
        if isinstance(node, RangeNode):
            refs = expand_range(node.min_col, node.min_row, node.max_col, node.max_row)
            return RangeValue(tuple(self.read_cell(ref) for ref in refs))
        if isinstance(node, UnaryNode):
            return self._eval_unary(node)
        if isinstance(node, BinaryNode):
            return self._eval_binary(node)
        if isinstance(node, FuncNode):
            return self._eval_func(node)
        raise TypeError(f"unknown AST node: {node!r}")

    # -- operators -----------------------------------------------------
    def _eval_unary(self, node: UnaryNode) -> object:
        value = self.evaluate(node.operand)
        if isinstance(value, CellError):
            return value
        number = as_number(value)
        if isinstance(number, CellError):
            return number
        return number if node.op == "+" else -number

    def _eval_binary(self, node: BinaryNode) -> object:
        left = self.evaluate(node.left)
        if isinstance(left, CellError):
            return left
        right = self.evaluate(node.right)
        if isinstance(right, CellError):
            return right
        op = node.op
        if op in ("+", "-", "*", "/", "^"):
            ln = as_number(left)
            if isinstance(ln, CellError):
                return ln
            rn = as_number(right)
            if isinstance(rn, CellError):
                return rn
            if op == "+":
                return ln + rn
            if op == "-":
                return ln - rn
            if op == "*":
                return ln * rn
            if op == "/":
                return divide(ln, rn)
            return power(ln, rn)
        return compare(left, right, op)

    # -- functions -----------------------------------------------------
    def _collect(self, args: list[Node]) -> list[tuple[object, bool]]:
        """Evaluate all arguments to (value, from_range) pairs, in order."""
        items: list[tuple[object, bool]] = []
        for arg in args:
            value = self.evaluate(arg)
            if isinstance(value, RangeValue):
                items.extend((v, True) for v in value.values)
            else:
                items.append((value, False))
        return items

    def _first_error(self, items: list[tuple[object, bool]]) -> object:
        for value, _ in items:
            if isinstance(value, CellError):
                return value
        return None

    def _eval_func(self, node: FuncNode) -> object:
        name = node.name
        args = node.args

        if name == "IF":
            if len(args) != 3:
                return CellError(VALUE)
            condition = self.evaluate(args[0])
            if isinstance(condition, CellError):
                return condition
            truthy = truth_value(condition)
            if isinstance(truthy, CellError):
                return truthy
            # Short-circuit: only the selected branch is evaluated.
            return self.evaluate(args[1] if truthy else args[2])

        if name == "ABS":
            if len(args) != 1:
                return CellError(VALUE)
            value = self.evaluate(args[0])
            if isinstance(value, CellError):
                return value
            number = as_number(value)
            if isinstance(number, CellError):
                return number
            return abs(number)

        if name == "ROUND":
            if not (1 <= len(args) <= 2):
                return CellError(VALUE)
            value = self.evaluate(args[0])
            if isinstance(value, CellError):
                return value
            number = as_number(value)
            if isinstance(number, CellError):
                return number
            if len(args) == 1:
                digits = 0
            else:
                digits_value = self.evaluate(args[1])
                if isinstance(digits_value, CellError):
                    return digits_value
                if isinstance(digits_value, int) and not isinstance(digits_value, bool):
                    digits = digits_value
                elif (
                    isinstance(digits_value, float)
                    and not isinstance(digits_value, bool)
                    and digits_value.is_integer()
                ):
                    digits = int(digits_value)
                else:
                    return CellError(VALUE)
            return round_half_away(number, digits)

        items = self._collect(args)
        error = self._first_error(items)
        if error is not None:
            return error

        if name == "SUM":
            total = 0
            for value, _ in items:
                if is_number(value):
                    total = total + value
            return total

        if name in ("AVG", "AVERAGE"):
            numbers = [v for v, _ in items if is_number(v)]
            if not numbers:
                return CellError(DIV_BY_ZERO)
            return divide(sum(numbers), len(numbers))

        if name in ("MIN", "MAX"):
            best = None
            for value, from_range in items:
                if is_number(value):
                    best = value if best is None else (min(best, value) if name == "MIN" else max(best, value))
                elif value is None:
                    if from_range:
                        continue  # empty cells inside ranges are ignored
                    value = 0  # direct empty reference counts as 0
                    best = value if best is None else (min(best, value) if name == "MIN" else max(best, value))
                else:
                    if from_range:
                        continue  # strings/booleans inside ranges are ignored
                    return CellError(VALUE)
            return 0 if best is None else best

        if name == "COUNT":
            return sum(1 for v, _ in items if is_number(v))

        if name == "CONCAT":
            return "".join(to_text(v) for v, _ in items)

        # Unknown functions are rejected by the parser; this is a safety net.
        return CellError(VALUE)


# ----------------------------------------------------------------------
def divide(a: object, b: object) -> object:
    if b == 0:
        return CellError(DIV_BY_ZERO)
    if isinstance(a, int) and isinstance(b, int) and a % b == 0:
        return a // b
    return a / b


def power(a: object, b: object) -> object:
    if isinstance(a, int) and isinstance(b, int) and b > 0 and abs(a) >= 2:
        # Bound the work: 9 ** (9 ** 9) would produce a billion-digit integer.
        # Past this the result is far beyond any spreadsheet-meaningful value.
        if math.log2(abs(a)) * b > 4095:
            return CellError(VALUE)
    try:
        result = a ** b
    except ZeroDivisionError:
        return CellError(DIV_BY_ZERO)
    except (OverflowError, ValueError):
        return CellError(VALUE)
    if isinstance(result, complex):
        return CellError(VALUE)
    return result


def round_half_away(x: object, digits: int) -> object:
    """Round half away from zero (spreadsheet convention).

    Ties are decided on the *decimal* representation of the value
    (``ROUND(2.675, 2) == 2.68``), using ``decimal`` for exactness.
    Returns an int when ``digits <= 0`` (or the input is already an int),
    a float otherwise.
    """
    if isinstance(x, float) and not math.isfinite(x):
        return x  # +/-inf and NaN round to themselves
    sign = -1 if x < 0 else 1
    magnitude = abs(x)
    if isinstance(magnitude, int):
        if digits >= 0:
            return sign * magnitude  # integers are already exact at >= 0 digits
        int_digits = len(str(magnitude)) if magnitude else 1
        if -digits > int_digits + 1:
            return 0  # the rounding unit dwarfs the whole number
        with localcontext() as ctx:
            ctx.prec = int_digits + 2
            rounded = Decimal(magnitude).quantize(
                Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP
            )
        return sign * int(rounded)
    # Float magnitude.  A float's exact decimal expansion terminates (e.g.
    # the subnormals need 324 places), so "rounding beyond that length" is
    # the only true no-op; anything else must actually quantize.
    source = Decimal(str(magnitude))
    fract_places = max(0, -source.as_tuple().exponent)
    if digits >= fract_places:
        # Already exact at that precision.  (When fract_places is 0 the
        # value is an integral float and digits must be 0 here, so an int
        # is returned to honour the digits <= 0 -> int contract.)
        if digits <= 0:
            return sign * int(magnitude)
        return sign * magnitude
    int_digits = len(str(int(magnitude))) if magnitude >= 1 else 1
    if digits < 0 and -digits > int_digits + 1:
        return 0
    with localcontext() as ctx:
        ctx.prec = int_digits + max(digits, 0) + 10
        rounded = source.quantize(
            Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP
        )
    if digits <= 0:
        return sign * int(rounded)
    return sign * float(rounded)


def compare(left: object, right: object, op: str) -> object:
    """Comparison semantics.

    * number vs number, string vs string, bool vs bool: compare directly
    * empty participates as 0 next to numbers and as "" next to strings
    * any other type mix (number vs string, number vs bool, ...) is simply
      unequal: ``=`` is False, ``<>`` is True, ordering comparisons False
    """
    if is_number(left) and is_number(right):
        return _apply_op(left, right, op)
    if isinstance(left, str) and isinstance(right, str):
        return _apply_op(left, right, op)
    if isinstance(left, bool) and isinstance(right, bool):
        return _apply_op(int(left), int(right), op)
    if left is None and is_number(right):
        return _apply_op(0, right, op)
    if is_number(left) and right is None:
        return _apply_op(left, 0, op)
    if left is None and right is None:
        return op == "="
    if left is None and isinstance(right, str):
        return _apply_op("", right, op)
    if isinstance(left, str) and right is None:
        return _apply_op(left, "", op)
    if op == "=":
        return False
    if op == "<>":
        return True
    return False


def _apply_op(a: object, b: object, op: str) -> bool:
    if op == "=":
        return a == b
    if op == "<>":
        return a != b
    if op == "<":
        return a < b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == ">=":
        return a >= b
    raise ValueError(f"unknown comparison operator: {op!r}")
