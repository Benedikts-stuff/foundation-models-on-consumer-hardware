"""Tests for the CellError type and the public exports."""

from __future__ import annotations

import sheetengine
from sheetengine import CellError, Spreadsheet


def test_public_exports():
    assert hasattr(sheetengine, "Spreadsheet")
    assert hasattr(sheetengine, "CellError")
    assert sheetengine.Spreadsheet is Spreadsheet


def test_error_code_attribute():
    err = CellError("#DIV/0!")
    assert err.code == "#DIV/0!"


def test_str_returns_code():
    assert str(CellError("#CYCLE!")) == "#CYCLE!"
    assert str(CellError("#REF!")) == "#REF!"
    assert str(CellError("#NAME?")) == "#NAME?"
    assert str(CellError("#VALUE!")) == "#VALUE!"
    assert str(CellError("#SYNTAX!")) == "#SYNTAX!"


def test_equality_by_code():
    assert CellError("#DIV/0!") == CellError("#DIV/0!")
    assert not CellError("#DIV/0!") == CellError("#VALUE!")


def test_inequality():
    assert CellError("#DIV/0!") != CellError("#VALUE!")
    assert not (CellError("#DIV/0!") != CellError("#DIV/0!"))


def test_equal_to_own_code_string():
    # Convenience beyond the spec: an error also equals its code string.
    assert CellError("#DIV/0!") == "#DIV/0!"
    assert not CellError("#DIV/0!") == "#VALUE!"
    assert not (CellError("#DIV/0!") != "#DIV/0!")


def test_not_equal_to_other_types():
    assert not CellError("#DIV/0!") == 1
    assert not CellError("#DIV/0!") is None


def test_hash_consistent_with_equality():
    assert hash(CellError("#DIV/0!")) == hash(CellError("#DIV/0!"))
    seen = {CellError("#DIV/0!")}
    assert CellError("#DIV/0!") in seen
    assert CellError("#VALUE!") not in seen


def test_code_must_be_string():
    import pytest

    with pytest.raises(TypeError):
        CellError(42)  # type: ignore[arg-type]
