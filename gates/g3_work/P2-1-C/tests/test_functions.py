import pytest

from sheetengine import CellError


class TestSum:
    def test_literals(self, sheet):
        sheet.set_cell("A1", "=SUM(1, 2, 3)")
        assert sheet.get_value("A1") == 6
        sheet.set_cell("A1", "=SUM()")
        assert sheet.get_value("A1") == 0
        sheet.set_cell("A1", "=SUM(-1, 1)")
        assert sheet.get_value("A1") == 0

    def test_range_ignores_strings_and_empty(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("A2", "x")
        sheet.set_cell("A3", 3)
        # A4 stays empty
        sheet.set_cell("B1", "=SUM(A1:A4)")
        assert sheet.get_value("B1") == 4

    def test_case_insensitive(self, sheet):
        sheet.set_cell("A1", 4)
        sheet.set_cell("B1", "=sum(a1)")
        assert sheet.get_value("B1") == 4
        sheet.set_cell("B1", "=SuM(a1)")
        assert sheet.get_value("B1") == 4

    def test_mixed_args_and_ranges(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("A2", 2)
        sheet.set_cell("B1", "=SUM(A1:A2, 10)")
        assert sheet.get_value("B1") == 13

    def test_direct_bool_counts(self, sheet):
        sheet.set_cell("A1", True)
        sheet.set_cell("B1", "=SUM(A1)")
        assert sheet.get_value("B1") == 1
        sheet.set_cell("B1", "=SUM(TRUE)")
        assert sheet.get_value("B1") == 1

    def test_bool_in_range_ignored(self, sheet):
        sheet.set_cell("A1", True)
        sheet.set_cell("A2", 2)
        sheet.set_cell("B1", "=SUM(A1:A2)")
        assert sheet.get_value("B1") == 2

    def test_propagates_range_error(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("A2", 5)
        sheet.set_cell("B1", "=SUM(A1:A2)")
        assert sheet.get_value("B1") == CellError("#DIV/0!")

    def test_floats(self, sheet):
        sheet.set_cell("A1", 1.5)
        sheet.set_cell("B1", "=SUM(A1, 2.25)")
        assert sheet.get_value("B1") == 3.75


class TestAvg:
    def test_literals(self, sheet):
        sheet.set_cell("A1", "=AVG(1, 2, 3)")
        assert sheet.get_value("A1") == 2
        sheet.set_cell("A1", "=AVERAGE(2, 4)")
        assert sheet.get_value("A1") == 3

    def test_range(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("A2", 2)
        sheet.set_cell("A3", 3)
        sheet.set_cell("B1", "=AVG(A1:A3)")
        assert sheet.get_value("B1") == 2

    def test_no_numeric_values(self, sheet):
        sheet.set_cell("A1", "=AVG()")
        assert sheet.get_value("A1") == CellError("#DIV/0!")
        sheet.set_cell("A1", '=AVG("a", "b")')
        assert sheet.get_value("A1") == CellError("#DIV/0!")
        sheet.set_cell("B1", "=AVG(C1:C2)")  # both empty
        assert sheet.get_value("B1") == CellError("#DIV/0!")


class TestMinMax:
    def test_literals(self, sheet):
        sheet.set_cell("A1", "=MIN(3, 1, 2)")
        assert sheet.get_value("A1") == 1
        sheet.set_cell("A1", "=MAX(3, 1, 2)")
        assert sheet.get_value("A1") == 3
        sheet.set_cell("A1", "=MIN(-5, 5)")
        assert sheet.get_value("A1") == -5
        sheet.set_cell("A1", "=MAX(-5, -2)")
        assert sheet.get_value("A1") == -2

    def test_empty_returns_zero(self, sheet):
        sheet.set_cell("A1", "=MIN()")
        assert sheet.get_value("A1") == 0
        sheet.set_cell("A1", "=MAX()")
        assert sheet.get_value("A1") == 0

    def test_range_ignores_text_and_empty(self, sheet):
        sheet.set_cell("A1", "x")
        sheet.set_cell("A2", 4)
        sheet.set_cell("A3", 1)
        sheet.set_cell("B1", "=MIN(A1:A4)")
        assert sheet.get_value("B1") == 1
        sheet.set_cell("B1", "=MAX(A1:A4)")
        assert sheet.get_value("B1") == 4

    def test_direct_string_is_value_error(self, sheet):
        sheet.set_cell("A1", '=MIN("abc")')
        assert sheet.get_value("A1") == CellError("#VALUE!")
        sheet.set_cell("A1", '=MAX(1, "abc")')
        assert sheet.get_value("A1") == CellError("#VALUE!")

    def test_direct_bool_counts(self, sheet):
        sheet.set_cell("A1", "=MIN(TRUE, 2)")
        assert sheet.get_value("A1") == 1


class TestCount:
    def test_excludes_strings_bools_empty(self, sheet):
        sheet.set_cell("A1", "=COUNT(1, 2.5, \"a\", TRUE, 3)")
        assert sheet.get_value("A1") == 3
        sheet.set_cell("A1", "=COUNT()")
        assert sheet.get_value("A1") == 0
        sheet.set_cell("A1", "=COUNT(TRUE, FALSE)")
        assert sheet.get_value("A1") == 0

    def test_range(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("A2", "x")
        sheet.set_cell("A3", True)
        sheet.set_cell("A4", 2)
        # A5 empty
        sheet.set_cell("B1", "=COUNT(A1:A5)")
        assert sheet.get_value("B1") == 2


class TestIf:
    def test_basic(self, sheet):
        sheet.set_cell("A1", "=IF(TRUE, 1, 2)")
        assert sheet.get_value("A1") == 1
        sheet.set_cell("A1", "=IF(FALSE, 1, 2)")
        assert sheet.get_value("A1") == 2
        sheet.set_cell("A1", '=if(true, "y", "n")')
        assert sheet.get_value("A1") == "y"

    def test_numeric_condition(self, sheet):
        sheet.set_cell("A1", "=IF(0, 1, 2)")
        assert sheet.get_value("A1") == 2
        sheet.set_cell("A1", "=IF(-1, 1, 2)")
        assert sheet.get_value("A1") == 1

    def test_empty_condition_is_false(self, sheet):
        sheet.set_cell("A1", "=IF(B1, 1, 2)")
        assert sheet.get_value("A1") == 2

    def test_short_circuit_spec_example(self, sheet):
        sheet.set_cell("A1", 0)
        sheet.set_cell("B1", "=IF(A1=0, 0, 10/A1)")
        assert sheet.get_value("B1") == 0
        sheet.set_cell("A1", 5)
        assert sheet.get_value("B1") == 2

    def test_short_circuit_avoids_error_in_unchosen_branch(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=IF(TRUE, 7, A1/0)")
        assert sheet.get_value("B1") == 7

    def test_chosen_branch_errors_normally(self, sheet):
        sheet.set_cell("A1", 0)
        sheet.set_cell("B1", "=IF(FALSE, 7, 10/A1)")
        assert sheet.get_value("B1") == CellError("#DIV/0!")

    def test_string_condition_is_value_error(self, sheet):
        sheet.set_cell("A1", '=IF("a", 1, 2)')
        assert sheet.get_value("A1") == CellError("#VALUE!")

    def test_error_condition_propagates(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=IF(A1>0, 1, 2)")
        assert sheet.get_value("B1") == CellError("#DIV/0!")


class TestAbs:
    def test_basic(self, sheet):
        sheet.set_cell("A1", "=ABS(-5)")
        assert sheet.get_value("A1") == 5
        sheet.set_cell("A1", "=ABS(5)")
        assert sheet.get_value("A1") == 5
        sheet.set_cell("A1", "=ABS(B1)")  # B1 empty -> 0
        assert sheet.get_value("A1") == 0

    def test_string_is_value_error(self, sheet):
        sheet.set_cell("A1", '=ABS("a")')
        assert sheet.get_value("A1") == CellError("#VALUE!")


class TestRound:
    @pytest.mark.parametrize(
        "formula,expected",
        [
            ("=ROUND(3.14159, 2)", 3.14),
            ("=ROUND(2.5)", 3),  # halves round away from zero
            ("=ROUND(-2.5)", -3),
            ("=ROUND(2.35, 1)", 2.4),
            ("=ROUND(2.45, 1)", 2.5),
            ("=ROUND(1234, -2)", 1200),
            ("=ROUND(999)", 999),
            ("=ROUND(2.5, 0)", 3),
            ("=ROUND(0.001, 2)", 0),
        ],
    )
    def test_round(self, sheet, formula, expected):
        sheet.set_cell("A1", formula)
        assert sheet.get_value("A1") == expected

    def test_string_is_value_error(self, sheet):
        sheet.set_cell("A1", '=ROUND("a")')
        assert sheet.get_value("A1") == CellError("#VALUE!")

    def test_int_input_with_whole_result_stays_int(self, sheet):
        sheet.set_cell("A1", "=ROUND(7)")
        assert isinstance(sheet.get_value("A1"), int)


class TestConcat:
    def test_strings(self, sheet):
        sheet.set_cell("A1", '=CONCAT("a", "b")')
        assert sheet.get_value("A1") == "ab"

    def test_numbers_formatted(self, sheet):
        sheet.set_cell("A1", '=CONCAT(1, 2.5, "x")')
        assert sheet.get_value("A1") == "12.5x"

    def test_empty(self, sheet):
        sheet.set_cell("A1", "=CONCAT()")
        assert sheet.get_value("A1") == ""

    def test_empty_cells_are_empty_string(self, sheet):
        sheet.set_cell("A1", "=CONCAT(B1, \"!\")")
        assert sheet.get_value("A1") == "!"

    def test_range_row_major(self, sheet):
        sheet.set_cell("A1", "a")
        sheet.set_cell("B1", "b")
        sheet.set_cell("A2", "c")
        sheet.set_cell("B2", "d")
        sheet.set_cell("C1", "=CONCAT(A1:B2)")
        assert sheet.get_value("C1") == "abcd"

    def test_bools(self, sheet):
        sheet.set_cell("A1", "=CONCAT(TRUE, FALSE)")
        assert sheet.get_value("A1") == "TRUEFALSE"

    def test_propagates_error(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=CONCAT(A1)")
        assert sheet.get_value("B1") == CellError("#DIV/0!")


class TestUnknownFunctions:
    @pytest.mark.parametrize("formula", ["=FOO(1)", "=BAR", "=Foo(1, 2)"])
    def test_unknown_function_is_name_error(self, sheet, formula):
        sheet.set_cell("A1", formula)
        assert sheet.get_value("A1") == CellError("#NAME?")


class TestNestedFunctions:
    def test_nested_calls(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("A2", 2)
        sheet.set_cell("B1", "=SUM(A1:A2)*2")
        assert sheet.get_value("B1") == 6

    def test_function_in_function_args(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("A2", 2)
        sheet.set_cell("A3", 3)
        sheet.set_cell("B1", "=ROUND(AVG(A1:A3), 1)")
        assert sheet.get_value("B1") == 2.0

    def test_if_with_functions(self, sheet):
        sheet.set_cell("A1", 10)
        sheet.set_cell("B1", "=IF(A1>5, SUM(A1, 1), ABS(-1))")
        assert sheet.get_value("B1") == 11
        sheet.set_cell("A1", 2)
        assert sheet.get_value("B1") == 1
