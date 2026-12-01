import pytest

from sheetengine import Spreadsheet


@pytest.fixture
def sheet() -> Spreadsheet:
    return Spreadsheet()
