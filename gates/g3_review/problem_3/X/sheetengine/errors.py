"""Error values and error codes for the sheetengine formula engine."""

from __future__ import annotations

DIV_BY_ZERO = "#DIV/0!"
CYCLE = "#CYCLE!"
REF = "#REF!"
NAME = "#NAME?"
VALUE = "#VALUE!"
SYNTAX = "#SYNTAX!"


class CellError:
    """An evaluation error stored as a cell's value.

    Equality is defined by the error ``code``: two ``CellError`` instances
    compare equal iff their codes are equal.  ``str(err)`` returns the code.
    """

    __slots__ = ("code",)

    def __init__(self, code: str):
        if not isinstance(code, str):
            raise TypeError("CellError code must be a string")
        self.code = code

    def __str__(self) -> str:
        return self.code

    def __repr__(self) -> str:
        return f"CellError({self.code!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CellError):
            return self.code == other.code
        # Convenience: an error compares equal to its code string too.
        if isinstance(other, str):
            return self.code == other
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return result  # type: ignore[return-value]
        return not result

    def __hash__(self) -> int:
        # Consistent with equality against the code string.
        return hash(self.code)


class FormulaError(Exception):
    """Raised by the tokenizer/parser for formulas that cannot be compiled.

    ``code`` is the error code that should be stored in the cell
    (``#SYNTAX!``, ``#NAME?`` or ``#REF!``).
    """

    __slots__ = ("code", "message")

    def __init__(self, code: str, message: str = ""):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}" if message else code)
