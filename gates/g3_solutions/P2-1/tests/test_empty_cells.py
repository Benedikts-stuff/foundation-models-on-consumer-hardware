"""Empty-cell semantics across arithmetic, comparisons, and functions."""

from __future__ import annotations

from sheetengine import Spreadsheet


def fresh() -> Spreadsheet:
    return Spreadsheet()


class TestEmptyCellBehavior:
    def test_get_value_of_unset_cell(self):
        s = fresh()
        assert s.get_value("A1") is None

    def test_empty_as_zero_in_addition(self):
        s = fresh()
        s.set_cell("A1", "=B1 + 5")
        assert s.get_value("A1") == 5

    def test_empty_as_zero_in_subtraction(self):
        s = fresh()
        s.set_cell("A1", "=5 - B1")
        assert s.get_value("A1") == 5
        s.set_cell("A1", "=B1 - 5")
        assert s.get_value("A1") == -5

    def test_empty_as_zero_in_multiplication(self):
        s = fresh()
        s.set_cell("A1", "=B1 * 5")
        assert s.get_value("A1") == 0

    def test_empty_as_zero_in_division(self):
        s = fresh()
        s.set_cell("A1", "=B1 / 4")
        assert s.get_value("A1") == 0

    def test_empty_as_zero_in_power(self):
        s = fresh()
        s.set_cell("A1", "=B1 ^ 3")
        assert s.get_value("A1") == 0

    def test_unary_on_empty(self):
        s = fresh()
        s.set_cell("A1", "=-B1")
        assert s.get_value("A1") == 0
        s.set_cell("A1", "=+B1")
        assert s.get_value("A1") == 0

    def test_empty_equals_zero(self):
        s = fresh()
        s.set_cell("A1", "=B1 = 0")
        assert s.get_value("A1") is True

    def test_empty_not_equal_number(self):
        s = fresh()
        s.set_cell("A1", "=B1 = 5")
        assert s.get_value("A1") is False

    def test_empty_equals_empty_string(self):
        s = fresh()
        s.set_cell("A1", '=B1 = ""')
        assert s.get_value("A1") is True

    def test_empty_not_equal_string(self):
        s = fresh()
        s.set_cell("A1", '=B1 = "x"')
        assert s.get_value("A1") is False

    def test_two_empty_cells_are_equal(self):
        s = fresh()
        s.set_cell("A1", "=B1 = C1")
        assert s.get_value("A1") is True

    def test_empty_in_sum_range(self):
        s = fresh()
        s.set_cell("B1", 1)
        s.set_cell("B3", 3)
        s.set_cell("A1", "=SUM(B1:B3)")
        assert s.get_value("A1") == 4

    def test_empty_in_concat(self):
        s = fresh()
        s.set_cell("A1", '=CONCAT(B1, "mid", C1)')
        assert s.get_value("A1") == "mid"

    def test_empty_in_count(self):
        s = fresh()
        s.set_cell("A1", "=COUNT(B1, B2)")
        assert s.get_value("A1") == 0

    def test_empty_in_abs_round(self):
        s = fresh()
        s.set_cell("A1", "=ABS(B1)")
        assert s.get_value("A1") == 0
        s.set_cell("A1", "=ROUND(B1, 2)")
        assert s.get_value("A1") == 0

    def test_empty_min_max_reference(self):
        s = fresh()
        s.set_cell("A1", "=MIN(B1)")
        assert s.get_value("A1") == 0
        s.set_cell("A1", "=MAX(B1)")
        assert s.get_value("A1") == 0

    def test_empty_as_false_in_if(self):
        s = fresh()
        s.set_cell("A1", "=IF(B1, 1, 2)")
        assert s.get_value("A1") == 2

    def test_filled_then_cleared_updates_dependents(self):
        s = fresh()
        s.set_cell("B1", 9)
        s.set_cell("A1", "=B1 + 1")
        assert s.get_value("A1") == 10
        s.clear_cell("B1")
        assert s.get_value("A1") == 1

    def test_formula_that_reads_self_as_empty_via_cycle_broken(self):
        s = fresh()
        s.set_cell("A1", "=A1 + 1")
        assert s.get_value("A1") == "#CYCLE!"
        s.clear_cell("A1")
        assert s.get_value("A1") is None
        s.set_cell("A1", 1)
        assert s.get_value("A1") == 1
