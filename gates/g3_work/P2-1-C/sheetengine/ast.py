"""AST node types for parsed formulas."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Num:
    value: int | float


@dataclass(frozen=True)
class Str:
    value: str


@dataclass(frozen=True)
class Bool:
    value: bool


@dataclass(frozen=True)
class Name:
    """A bare identifier that is not TRUE/FALSE (evaluates to #NAME?)."""

    name: str


@dataclass(frozen=True)
class CellRef:
    ref: str


@dataclass(frozen=True)
class Range:
    """A rectangular range between two normalized refs (order-independent)."""

    start: str
    end: str


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple = field(default_factory=tuple)


@dataclass(frozen=True)
class BinOp:
    op: str
    left: object
    right: object


@dataclass(frozen=True)
class UnaryOp:
    op: str
    operand: object
