"""AST evaluator with spreadsheet value semantics.

Values are ``int``, ``float``, ``bool``, ``str``, ``None`` (empty cell), or
``CellError``.  ``read`` maps a normalized cell reference to its current
value (``None`` when the cell is empty).
"""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from .ast import BinOp, Bool, Call, CellRef, Name, Num, Range, Str, UnaryOp
from .cellref import expand_range
from .errors import CellError, DIV_BY_ZERO, NAME, SYNTAX, VALUE


class _BadValue(Exception):
    """Internal: a value cannot be used in a numeric/string operation."""


def _coerce_number(v):
    if isinstance(v, bool):
        return 1 if v else 0
    if isinstance(v, (int, float)):
        return v
    if v is None:
        return 0
    raise _BadValue()


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _cmp_key(v):
    """Rank values for comparison: numbers (0) sort below strings (1).

    ``None`` (empty) behaves as 0 next to numbers and is ranked as a number.
    """
    if isinstance(v, str):
        return (1, v)
    return (0, _coerce_number(v))


def _binop(op, left, right):
    if isinstance(left, CellError):
        return left
    if isinstance(right, CellError):
        return right
    if op in ("+", "-", "*", "/", "^"):
        if isinstance(left, str) or isinstance(right, str):
            raise _BadValue()
        a, b = _coerce_number(left), _coerce_number(right)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            if b == 0:
                return CellError(DIV_BY_ZERO)
            return a / b
        try:
            result = a ** b
        except ZeroDivisionError:
            return CellError(DIV_BY_ZERO)
        except OverflowError:
            raise _BadValue()
        if isinstance(result, complex):
            raise _BadValue()
        return result
    kl, kr = _cmp_key(left), _cmp_key(right)
    if op == "=":
        return kl == kr
    if op == "<>":
        return kl != kr
    if op == "<":
        return kl < kr
    if op == "<=":
        return kl <= kr
    if op == ">":
        return kl > kr
    if op == ">=":
        return kl >= kr
    raise _BadValue()


def _coerce_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    if isinstance(v, (int, float)):
        return v != 0
    raise _BadValue()


def _collect_items(call: Call, read) -> list[tuple[object, bool]] | CellError:
    """Evaluate a non-IF call's arguments into ``(value, in_range)`` items.

    Returns the first ``CellError`` encountered instead of the item list.
    """
    items: list[tuple[object, bool]] = []
    for arg in call.args:
        if isinstance(arg, Range):
            for ref in expand_range(arg.start, arg.end):
                v = read(ref)
                if isinstance(v, CellError):
                    return v
                items.append((v, True))
        else:
            v = _eval(arg, read)
            if isinstance(v, CellError):
                return v
            items.append((v, False))
    return items


def _agg_numbers(items) -> list:
    nums = []
    for v, in_range in items:
        if isinstance(v, bool):
            if not in_range:
                nums.append(1 if v else 0)
        elif _is_number(v):
            nums.append(v)
    return nums


def _fn_sum(items):
    return sum(_agg_numbers(items))


def _fn_avg(items):
    nums = _agg_numbers(items)
    if not nums:
        return CellError(DIV_BY_ZERO)
    return sum(nums) / len(nums)


def _fn_minmax(items, fn):
    nums = []
    for v, in_range in items:
        if isinstance(v, str) and not in_range:
            return CellError(VALUE)
        if isinstance(v, bool):
            if not in_range:
                nums.append(1 if v else 0)
        elif _is_number(v):
            nums.append(v)
    if not nums:
        return 0
    return fn(nums)


def _fn_count(items):
    return sum(1 for v, _ in items if _is_number(v))


def _fn_abs(items):
    if len(items) != 1:
        return CellError(VALUE)
    v = items[0][0]
    if isinstance(v, str):
        raise _BadValue()
    return abs(_coerce_number(v))


def _round_int(x: int, digits: int) -> int:
    """Round an int ``digits`` places, halves away from zero, exactly."""
    if digits >= 0:
        return x
    q = 10 ** (-digits)
    rounded = (abs(x) + q // 2) // q * q
    return -rounded if x < 0 else rounded


def _fn_round(items):
    if len(items) not in (1, 2):
        return CellError(VALUE)
    x_raw = items[0][0]
    x = _coerce_number(x_raw)
    digits = 0
    if len(items) == 2:
        d = items[1][0]
        if isinstance(d, bool) or not isinstance(d, int):
            raise _BadValue()
        digits = d
    if isinstance(x_raw, int) and not isinstance(x_raw, bool):
        return _round_int(x, digits)
    try:
        quantum = Decimal(1).scaleb(-digits)
        rounded = Decimal(repr(x)).quantize(quantum, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise _BadValue()
    return float(rounded)


def _format_value(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, str):
        return v
    return str(v)


def _fn_concat(items):
    return "".join(_format_value(v) for v, _ in items)


def _eval_if(call: Call, read):
    if len(call.args) != 3:
        return CellError(VALUE)
    cond = _eval(call.args[0], read)
    if isinstance(cond, CellError):
        return cond
    truthy = _coerce_bool(cond)
    branch = call.args[1] if truthy else call.args[2]
    return _eval(branch, read)


_FUNCTIONS = {
    "SUM": _fn_sum,
    "AVG": _fn_avg,
    "AVERAGE": _fn_avg,
    "MIN": lambda items: _fn_minmax(items, min),
    "MAX": lambda items: _fn_minmax(items, max),
    "COUNT": _fn_count,
    "ABS": _fn_abs,
    "ROUND": _fn_round,
    "CONCAT": _fn_concat,
}


def _eval_call(call: Call, read):
    name = call.name
    if name == "IF":
        return _eval_if(call, read)
    fn = _FUNCTIONS.get(name)
    if fn is None:
        return CellError(NAME)
    items = _collect_items(call, read)
    if isinstance(items, CellError):
        return items
    return fn(items)


def _eval(node, read):
    if isinstance(node, (Num, Str, Bool)):
        return node.value
    if isinstance(node, Name):
        return CellError(NAME)
    if isinstance(node, CellRef):
        return read(node.ref)
    if isinstance(node, UnaryOp):
        v = _eval(node.operand, read)
        if isinstance(v, CellError):
            return v
        if isinstance(v, str):
            raise _BadValue()
        n = _coerce_number(v)
        return -n if node.op == "-" else n
    if isinstance(node, BinOp):
        return _binop(node.op, _eval(node.left, read), _eval(node.right, read))
    if isinstance(node, Call):
        return _eval_call(node, read)
    raise _BadValue()


def evaluate(node, read) -> object:
    """Evaluate an AST node; ``read(ref)`` resolves cell values.

    Never raises: all value problems become ``CellError``s.
    """
    try:
        return _eval(node, read)
    except _BadValue:
        return CellError(VALUE)
    except ZeroDivisionError:
        return CellError(DIV_BY_ZERO)
    except (OverflowError, InvalidOperation):
        return CellError(VALUE)
    except RecursionError:
        return CellError(SYNTAX)
