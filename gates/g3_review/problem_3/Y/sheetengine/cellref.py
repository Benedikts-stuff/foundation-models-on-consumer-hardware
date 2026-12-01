"""Cell reference parsing, normalization, and range expansion."""

import re

_REF_RE = re.compile(r"\A([A-Za-z]+)([0-9]+)\Z")


def normalize_ref(ref: str) -> str:
    """Normalize a cell reference to canonical uppercase form (e.g. ``"aa10"`` -> ``"AA10"``).

    Raises ``ValueError`` for invalid references such as ``"1A"``, ``"A0"``, ``""``.
    """
    if not isinstance(ref, str):
        raise ValueError(f"invalid cell reference: {ref!r}")
    m = _REF_RE.match(ref)
    if m is None:
        raise ValueError(f"invalid cell reference: {ref!r}")
    col, row_s = m.group(1), m.group(2)
    try:
        row = int(row_s)
    except ValueError:
        raise ValueError(f"invalid cell reference: {ref!r}") from None
    if row < 1:
        raise ValueError(f"invalid cell reference: {ref!r}")
    return col.upper() + str(row)


def parse_ref(ref: str) -> tuple[int, int]:
    """Return ``(column_number, row)`` for an already-normalized reference."""
    m = _REF_RE.match(ref)
    if m is None:
        raise ValueError(f"invalid cell reference: {ref!r}")
    try:
        row = int(m.group(2))
    except ValueError:
        raise ValueError(f"invalid cell reference: {ref!r}") from None
    return col_to_num(m.group(1).upper()), row


def col_to_num(col: str) -> int:
    """Convert a column letter sequence to a 1-based number (A=1, Z=26, AA=27)."""
    n = 0
    for ch in col:
        n = n * 26 + (ord(ch) - 64)
    return n


def num_to_col(n: int) -> str:
    """Convert a 1-based column number to its letter sequence."""
    out = []
    while n > 0:
        n, r = divmod(n - 1, 26)
        out.append(chr(65 + r))
    return "".join(reversed(out))


def expand_range(start: str, end: str) -> list[str]:
    """Expand the rectangular range between two normalized refs, row-major.

    The order of the endpoints does not matter: ``B3:A1`` covers the same
    rectangle as ``A1:B3``.
    """
    c1, r1 = parse_ref(start)
    c2, r2 = parse_ref(end)
    cmin, cmax = min(c1, c2), max(c1, c2)
    rmin, rmax = min(r1, r2), max(r1, r2)
    return [num_to_col(c) + str(r) for r in range(rmin, rmax + 1) for c in range(cmin, cmax + 1)]
