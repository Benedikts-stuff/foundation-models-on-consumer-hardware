"""Cell reference parsing, normalization and range expansion."""

from __future__ import annotations

import re

_MAX_COLUMN = 16384  # like XLSX: XFD
_MAX_ROW = 1_048_576

_REF_RE = re.compile(r"\A([A-Za-z]{1,3})([0-9]+)\Z")


def column_index(letters: str) -> int:
    """Convert column letters to a 1-based index: A=1, Z=26, AA=27, ..."""
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch.upper()) - ord("A") + 1)
    return index


def normalize_ref(ref: str) -> str:
    """Normalize a cell reference to uppercase canonical form.

    Raises ``ValueError`` for invalid references such as ``"1A"``, ``"A0"``,
    ``""``, ``"A-1"`` or out-of-bounds columns/rows.
    """
    if not isinstance(ref, str):
        raise ValueError(f"cell reference must be a string, got {type(ref).__name__}")
    match = _REF_RE.match(ref.strip())
    if match is None:
        raise ValueError(f"invalid cell reference: {ref!r}")
    letters, row_text = match.groups()
    row = int(row_text)
    col = column_index(letters)
    if row < 1 or row > _MAX_ROW or col < 1 or col > _MAX_COLUMN:
        raise ValueError(f"cell reference out of bounds: {ref!r}")
    return f"{letters.upper()}{row}"


def ref_parts(ref: str) -> tuple[int, int]:
    """Split a normalized reference into (column_index, row)."""
    match = _REF_RE.match(ref)
    if match is None:
        raise ValueError(f"not a normalized cell reference: {ref!r}")
    return column_index(match.group(1)), int(match.group(2))


def make_ref(col: int, row: int) -> str:
    """Build a normalized reference from a 1-based column index and row."""
    letters = ""
    while col > 0:
        col, rem = divmod(col - 1, 26)
        letters = chr(ord("A") + rem) + letters
    return f"{letters}{row}"


def normalize_range(start: str, end: str) -> tuple[int, int, int, int]:
    """Return (min_col, min_row, max_col, max_row) for two references.

    The order of the endpoints does not matter: ``B3:A1`` covers the same
    rectangle as ``A1:B3``.
    """
    c1, r1 = ref_parts(start)
    c2, r2 = ref_parts(end)
    return (
        min(c1, c2),
        min(r1, r2),
        max(c1, c2),
        max(r1, r2),
    )


def expand_range(min_col: int, min_row: int, max_col: int, max_row: int) -> list[str]:
    """Expand a normalized rectangle to references in row-major order."""
    refs: list[str] = []
    for row in range(min_row, max_row + 1):
        for col in range(min_col, max_col + 1):
            refs.append(make_ref(col, row))
    return refs
