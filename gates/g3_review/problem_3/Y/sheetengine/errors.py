"""Error values and error code constants for the spreadsheet engine."""


class CellError:
    """An evaluation error stored as a cell's value."""

    __slots__ = ("code",)

    def __init__(self, code: str):
        self.code = code

    def __str__(self) -> str:
        return self.code

    def __repr__(self) -> str:
        return f"CellError({self.code!r})"

    def __eq__(self, other) -> bool:
        if isinstance(other, CellError):
            return self.code == other.code
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.code)


DIV_BY_ZERO = "#DIV/0!"
CYCLE = "#CYCLE!"
REF = "#REF!"
NAME = "#NAME?"
VALUE = "#VALUE!"
SYNTAX = "#SYNTAX!"
