"""Miscellaneous scenarios: whole-workbook behavior, large ranges, lifecycle."""

from __future__ import annotations

from sheetengine import CellError, Spreadsheet


class TestFormulaLifecycle:
    def test_set_get_replace_clear_cycle(self, sheet):
        sheet.set_cell("A1", 1)
        assert sheet.get_value("A1") == 1
        sheet.set_cell("A1", "=A1 * 2")  # now depends on itself? No: literal replaced...
        # NOTE: A1 is a literal 1, so "=A1 * 2" is a self reference -> cycle.
        assert sheet.get_value("A1") == CellError("#CYCLE!")
        sheet.set_cell("A1", "=5")
        assert sheet.get_value("A1") == 5
        sheet.set_cell("A1", None)
        assert sheet.get_value("A1") is None

    def test_set_same_formula_twice_is_stable(self, sheet):
        sheet.set_cell("A1", 3)
        sheet.set_cell("B1", "=A1 + 1")
        sheet.set_cell("B1", "=A1 + 1")
        assert sheet.get_value("B1") == 4
        assert sheet.get_dependencies("B1") == {"A1"}

    def test_formula_with_no_dependencies(self, sheet):
        sheet.set_cell("A1", "=2 + 2")
        assert sheet.get_value("A1") == 4
        assert sheet.get_dependencies("A1") == set()

    def test_whitespace_in_formula(self, sheet):
        sheet.set_cell("A1", "=   1   +   2  ")
        assert sheet.get_value("A1") == 3

    def test_formula_without_lequals_is_literal(self, sheet):
        sheet.set_cell("A1", "1 + 1")
        assert sheet.get_value("A1") == "1 + 1"

    def test_value_types_preserved(self, sheet):
        sheet.set_cell("A1", "=4/2")
        assert isinstance(sheet.get_value("A1"), int)
        sheet.set_cell("A1", "=4/3")
        assert isinstance(sheet.get_value("A1"), float)
        sheet.set_cell("A1", "=1=2")
        assert isinstance(sheet.get_value("A1"), bool)
        sheet.set_cell("A1", '="x"')
        assert isinstance(sheet.get_value("A1"), str)

    def test_overwrite_literal_with_formula_and_back(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=A1 + 1")
        sheet.set_cell("A1", "=B1 + 1")  # cycle now
        assert sheet.get_value("A1") == CellError("#CYCLE!")
        sheet.set_cell("A1", 1)
        assert sheet.get_value("A1") == 1
        assert sheet.get_value("B1") == 2

    def test_many_updates(self, sheet):
        sheet.set_cell("B1", "=A1 * 2")
        for i in range(1, 200):
            sheet.set_cell("A1", i)
            assert sheet.get_value("B1") == 2 * i


class TestLargeRanges:
    def test_large_range_expansion_and_sum(self):
        s = Spreadsheet()
        s.set_cell("A1", "=SUM(A1:Z100)")  # includes itself -> cycle
        assert s.get_value("A1") == CellError("#CYCLE!")
        # use a non-self range:
        s.set_cell("A1", "=SUM(A2:Z100)")
        assert len(s.get_dependencies("A1")) == 26 * 99

    def test_large_range_values(self):
        s = Spreadsheet()
        # fill column A rows 2..11 with 1..10
        for i in range(1, 11):
            s.set_cell(f"A{i + 1}", i)
        s.set_cell("B1", "=SUM(A2:A11)")
        assert s.get_value("B1") == 55
        s.set_cell("B1", "=COUNT(A2:A11)")
        assert s.get_value("B1") == 10
        s.set_cell("B1", "=MIN(A2:A11)")
        assert s.get_value("B1") == 1
        s.set_cell("B1", "=MAX(A2:A11)")
        assert s.get_value("B1") == 10

    def test_range_row_major_concat_order(self):
        s = Spreadsheet()
        grid = {
            "A1": "a1", "B1": "b1",
            "A2": "a2", "B2": "b2",
        }
        for ref, value in grid.items():
            s.set_cell(ref, value)
        s.set_cell("Z1", "=CONCAT(A1:B2)")
        assert s.get_value("Z1") == "a1b1a2b2"


class TestScenario:
    def test_small_budget_sheet(self):
        s = Spreadsheet()
        s.set_cell("A1", 100)  # income
        s.set_cell("A2", 30)   # rent
        s.set_cell("A3", 20.5)  # food
        s.set_cell("B1", "=A1 - SUM(A2:A3)")
        s.set_cell("B2", "=IF(B1 > 0, \"ok\", \"broke\")")
        s.set_cell("B3", "=ROUND(B1, 0)")
        s.set_cell("B4", "=COUNT(A1:A3)")
        assert s.get_value("B1") == 49.5
        assert s.get_value("B2") == "ok"
        assert s.get_value("B3") == 50
        assert s.get_value("B4") == 3
        s.set_cell("A3", 150)  # overspend: 100 - (30 + 150)
        assert s.get_value("B1") == -80
        assert s.get_value("B2") == "broke"
        assert s.get_value("B3") == -80

    def test_error_containment(self):
        s = Spreadsheet()
        s.set_cell("A1", "=1/0")
        s.set_cell("A2", "=A1 + 1")
        s.set_cell("A3", "=IF(A1 = \"x\", 1, 2)")  # A1 is an error -> propagates
        s.set_cell("B1", "=SUM(A2:A3)")
        s.set_cell("C1", 99)  # unrelated
        assert s.get_value("A2") == CellError("#DIV/0!")
        assert s.get_value("A3") == CellError("#DIV/0!")
        assert s.get_value("B1") == CellError("#DIV/0!")
        assert s.get_value("C1") == 99
        s.set_cell("A1", 1)
        assert s.get_value("A2") == 2
        assert s.get_value("A3") == 2
        assert s.get_value("B1") == 4
