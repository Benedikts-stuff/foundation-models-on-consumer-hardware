"""Shared fixtures for the sheetengine test suite."""

from __future__ import annotations

import pytest

from sheetengine import Spreadsheet


@pytest.fixture
def sheet() -> Spreadsheet:
    return Spreadsheet()


@pytest.fixture
def calc():
    """Evaluate a standalone formula (no other cells set)."""

    def _calc(formula: str):
        s = Spreadsheet()
        s.set_cell("A1", formula)
        return s.get_value("A1")

    return _calc
