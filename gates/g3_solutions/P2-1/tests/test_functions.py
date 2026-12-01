"""Built-in functions: SUM, AVG/AVERAGE, MIN, MAX, COUNT, IF, ABS, ROUND,
CONCAT, unknown functions and arity errors."""

from __future__ import annotations

from sheetengine import CellError, Spreadsheet


def fill(sheet: Spreadsheet, values: dict) -> None:
    for ref, value in values.items():
        sheet.set_cell(ref, value)


class TestSum:
    def test_literal_args(self, calc):
        assert calc("=SUM(1, 2, 3)") == 6
        assert isinstance(calc("=SUM(1, 2, 3)"), int)

    def test_single_arg(self, calc):
        assert calc("=SUM(5)") == 5

    def test_no_args_is_zero(self, calc):
        assert calc("=SUM()") == 0

    def test_negative_numbers(self, calc):
        assert calc("=SUM(-1, 2, -3)") == -2

    def test_cell_reference(self, sheet):
        sheet.set_cell("A1", 10)
        sheet.set_cell("B1", "=SUM(A1)")
        assert sheet.get_value("B1") == 10

    def test_range(self, sheet):
        fill(sheet, {"B1": 1, "B2": 2, "B3": 3})
        sheet.set_cell("A1", "=SUM(B1:B3)")
        assert sheet.get_value("A1") == 6

    def test_2d_range(self, sheet):
        fill(sheet, {"A1": 1, "B1": 2, "A2": 3, "B2": 4})
        sheet.set_cell("Z1", "=SUM(A1:B2)")
        assert sheet.get_value("Z1") == 10

    def test_mixed_args_and_ranges(self, sheet):
        fill(sheet, {"B1": 1, "B2": 2})
        sheet.set_cell("A1", "=SUM(B1:B2, 10)")
        assert sheet.get_value("A1") == 13

    def test_ignores_empty_cells_in_ranges(self, sheet):
        sheet.set_cell("A1", "=SUM(B1:B3)")
        sheet.set_cell("B1", 1)
        sheet.set_cell("B3", 3)
        assert sheet.get_value("A1") == 4

    def test_ignores_strings_in_ranges(self, sheet):
        fill(sheet, {"B1": 1, "B2": "text", "B3": 2.5})
        sheet.set_cell("A1", "=SUM(B1:B3)")
        assert sheet.get_value("A1") == 3.5

    def test_ignores_strings_and_bools_in_direct_args(self, calc):
        assert calc('=SUM("abc", 5)') == 5
        assert calc("=SUM(TRUE, 5)") == 5

    def test_float_accumulation(self, calc):
        assert calc("=SUM(1, 2.5)") == 3.5
        assert isinstance(calc("=SUM(1, 2.5)"), float)

    def test_empty_range_is_zero(self, sheet):
        sheet.set_cell("A1", "=SUM(B1:B2)")
        assert sheet.get_value("A1") == 0

    def test_propagates_error_from_range(self, sheet):
        fill(sheet, {"B1": 1, "B2": "=1/0"})
        sheet.set_cell("A1", "=SUM(B1:B2)")
        assert sheet.get_value("A1") == CellError("#DIV/0!")

    def test_propagates_error_from_arg(self, sheet):
        sheet.set_cell("B1", "=1/0")
        sheet.set_cell("A1", "=SUM(B1, 2)")
        assert sheet.get_value("A1") == CellError("#DIV/0!")

    def test_case_insensitive_name(self, calc):
        assert calc("=sum(1,2)") == 3
        assert calc("=SuM(1,2)") == 3


class TestAvg:
    def test_basic(self, calc):
        assert calc("=AVG(1, 2, 3)") == 2
        assert isinstance(calc("=AVG(1, 2, 3)"), int)

    def test_inexact_mean_is_float(self, calc):
        assert calc("=AVG(1, 2)") == 1.5

    def test_average_alias(self, calc):
        assert calc("=AVERAGE(2, 4)") == 3

    def test_ignores_non_numeric(self, calc):
        assert calc('=AVG("x", 2, 4)') == 3
        assert calc("=AVG(TRUE, 4)") == 4

    def test_no_numeric_values_div_by_zero(self, calc):
        assert calc("=AVG()") == "#DIV/0!"
        assert calc('=AVG("x", "y")') == "#DIV/0!"

    def test_range_with_holes(self, sheet):
        fill(sheet, {"B1": 1, "B2": 3, "B4": 5})
        sheet.set_cell("A1", "=AVG(B1:B4)")
        assert sheet.get_value("A1") == 3

    def test_propagates_error(self, sheet):
        sheet.set_cell("B1", "=1/0")
        sheet.set_cell("A1", "=AVG(B1, 2)")
        assert sheet.get_value("A1") == CellError("#DIV/0!")


class TestMinMax:
    def test_min(self, calc):
        assert calc("=MIN(3, 1, 2)") == 1

    def test_max(self, calc):
        assert calc("=MAX(3, 1, 2)") == 3

    def test_min_negative(self, calc):
        assert calc("=MIN(-5, 0, 7)") == -5

    def test_empty_args_zero(self, calc):
        assert calc("=MIN()") == 0
        assert calc("=MAX()") == 0

    def test_empty_range_zero(self, sheet):
        sheet.set_cell("A1", "=MIN(B1:B3)")
        assert sheet.get_value("A1") == 0
        sheet.set_cell("A1", "=MAX(B1:B3)")
        assert sheet.get_value("A1") == 0

    def test_direct_empty_reference_counts_as_zero(self, sheet):
        sheet.set_cell("A1", "=MIN(B1, 5)")
        assert sheet.get_value("A1") == 0
        sheet.set_cell("A1", "=MAX(B1, -5)")
        assert sheet.get_value("A1") == 0

    def test_direct_string_is_value_error(self, calc):
        assert calc('=MIN("abc")') == "#VALUE!"
        assert calc('=MAX("abc")') == "#VALUE!"
        assert calc('=MIN(1, "abc")') == "#VALUE!"

    def test_direct_bool_is_value_error(self, calc):
        assert calc("=MIN(TRUE)") == "#VALUE!"
        assert calc("=MAX(FALSE)") == "#VALUE!"

    def test_range_ignores_strings_and_bools(self, sheet):
        fill(sheet, {"B1": 5, "B2": "text", "B3": 1, "B4": True})
        sheet.set_cell("A1", "=MIN(B1:B4)")
        assert sheet.get_value("A1") == 1
        sheet.set_cell("A1", "=MAX(B1:B4)")
        assert sheet.get_value("A1") == 5

    def test_range_with_only_non_numeric_is_zero(self, sheet):
        fill(sheet, {"B1": "a", "B2": "b"})
        sheet.set_cell("A1", "=MIN(B1:B2)")
        assert sheet.get_value("A1") == 0

    def test_mixed_args_and_range(self, sheet):
        fill(sheet, {"B1": 4, "B2": 9})
        sheet.set_cell("A1", "=MIN(B1:B2, 6)")
        assert sheet.get_value("A1") == 4
        sheet.set_cell("A1", "=MAX(B1:B2, 6)")
        assert sheet.get_value("A1") == 9

    def test_propagates_error(self, sheet):
        sheet.set_cell("B1", "=1/0")
        sheet.set_cell("A1", "=MIN(B1, 2)")
        assert sheet.get_value("A1") == CellError("#DIV/0!")


class TestCount:
    def test_counts_numbers(self, calc):
        assert calc("=COUNT(1, 2, 3)") == 3
        assert isinstance(calc("=COUNT(1, 2, 3)"), int)

    def test_excludes_bools_strings_empty(self, calc):
        assert calc('=COUNT(TRUE, "x", 1, 2.5)') == 2
        assert calc("=COUNT()") == 0
        assert calc('=COUNT("abc")') == 0
        assert calc("=COUNT(TRUE)") == 0

    def test_range(self, sheet):
        fill(sheet, {"B1": 1, "B2": "text", "B3": 3.5, "B5": 10})
        sheet.set_cell("A1", "=COUNT(B1:B5)")
        assert sheet.get_value("A1") == 3  # B1, B3, B5 are numbers; text and empty ignored

    def test_count_of_formula_cells(self, sheet):
        fill(sheet, {"B1": "=2+2", "B2": 7})
        sheet.set_cell("A1", "=COUNT(B1:B2)")
        assert sheet.get_value("A1") == 2

    def test_empty_range_zero(self, sheet):
        sheet.set_cell("A1", "=COUNT(B1:B2)")
        assert sheet.get_value("A1") == 0


class TestIf:
    def test_true_branch(self, calc):
        assert calc("=IF(TRUE, 1, 2)") == 1

    def test_false_branch(self, calc):
        assert calc("=IF(FALSE, 1, 2)") == 2

    def test_numeric_condition_nonzero(self, calc):
        assert calc("=IF(1, 10, 20)") == 10
        assert calc("=IF(0, 10, 20)") == 20
        assert calc("=IF(-1, 10, 20)") == 10
        assert calc("=IF(0.5, 10, 20)") == 10

    def test_empty_condition_is_false(self, sheet):
        sheet.set_cell("A1", "=IF(B1, 10, 20)")
        assert sheet.get_value("A1") == 20

    def test_short_circuits_spec_example(self, sheet):
        sheet.set_cell("A1", 0)
        sheet.set_cell("B1", "=IF(A1=0, 0, 10/A1)")
        assert sheet.get_value("B1") == 0
        sheet.set_cell("A1", 2)
        assert sheet.get_value("B1") == 5

    def test_short_circuits_error_branch(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=IF(FALSE, A1, 5)")
        assert sheet.get_value("B1") == 5
        sheet.set_cell("B1", "=IF(TRUE, A1, 5)")
        assert sheet.get_value("B1") == CellError("#DIV/0!")

    def test_error_in_condition_propagates(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=IF(A1, 1, 2)")
        assert sheet.get_value("B1") == CellError("#DIV/0!")

    def test_string_condition_is_value_error(self, calc):
        assert calc('=IF("abc", 1, 2)') == "#VALUE!"

    def test_nested_if(self, calc):
        assert calc("=IF(TRUE, IF(FALSE, 1, 2), 3)") == 2

    def test_string_results(self, calc):
        assert calc('=IF(TRUE, "yes", "no")') == "yes"
        assert calc('=IF(1>2, "yes", "no")') == "no"

    def test_arity_mismatch(self, calc):
        assert calc("=IF(1, 2)") == "#VALUE!"
        assert calc("=IF(1, 2, 3, 4)") == "#VALUE!"


class TestAbs:
    def test_positive(self, calc):
        assert calc("=ABS(3)") == 3

    def test_negative(self, calc):
        assert calc("=ABS(-3)") == 3

    def test_float(self, calc):
        assert calc("=ABS(-3.5)") == 3.5

    def test_zero(self, calc):
        assert calc("=ABS(0)") == 0

    def test_empty_cell_counts_as_zero(self, sheet):
        sheet.set_cell("A1", "=ABS(B1)")
        assert sheet.get_value("A1") == 0

    def test_string_is_value_error(self, calc):
        assert calc('=ABS("x")') == "#VALUE!"

    def test_bool_is_value_error(self, calc):
        assert calc("=ABS(TRUE)") == "#VALUE!"

    def test_propagates_error(self, sheet):
        sheet.set_cell("B1", "=1/0")
        sheet.set_cell("A1", "=ABS(B1)")
        assert sheet.get_value("A1") == CellError("#DIV/0!")

    def test_arity_mismatch(self, calc):
        assert calc("=ABS()") == "#VALUE!"
        assert calc("=ABS(1, 2)") == "#VALUE!"


class TestRound:
    def test_default_digits(self, calc):
        assert calc("=ROUND(2.5)") == 3
        assert calc("=ROUND(2.4)") == 2

    def test_negative_values_round_away_from_zero(self, calc):
        assert calc("=ROUND(-2.5)") == -3
        assert calc("=ROUND(-2.4)") == -2
        assert calc("=ROUND(-0.5)") == -1

    def test_half_up_on_positive(self, calc):
        assert calc("=ROUND(0.5)") == 1
        assert calc("=ROUND(1.5, 0)") == 2

    def test_fractional_digits(self, calc):
        assert calc("=ROUND(2.675, 2)") == 2.68
        assert calc("=ROUND(0.125, 2)") == 0.13
        assert calc("=ROUND(2.345, 2)") in (2.34, 2.35)  # binary float edge, accept either
        assert calc("=ROUND(1.005, 2)") in (1.0, 1.01)  # binary float edge, accept either

    def test_negative_digits(self, calc):
        assert calc("=ROUND(1234, -2)") == 1200
        assert calc("=ROUND(-1234, -2)") == -1200
        assert calc("=ROUND(1499, -3)") == 1000

    def test_return_types(self, calc):
        assert isinstance(calc("=ROUND(2.5)"), int)
        assert isinstance(calc("=ROUND(1234, -2)"), int)
        assert isinstance(calc("=ROUND(2.34, 1)"), float)

    def test_empty_cell_counts_as_zero(self, sheet):
        sheet.set_cell("A1", "=ROUND(B1, 2)")
        assert sheet.get_value("A1") == 0

    def test_non_numeric_arg(self, calc):
        assert calc('=ROUND("x")') == "#VALUE!"

    def test_non_integer_digits(self, calc):
        assert calc("=ROUND(2.5, 1.5)") == "#VALUE!"
        assert calc('=ROUND(2.5, "2")') == "#VALUE!"

    def test_huge_digit_count_is_safe(self, calc):
        # Must not overflow during rounding; an int input is already exact.
        assert calc("=ROUND(1, 500)") == 1
        assert calc("=ROUND(1.5, 500)") == 1.5

    def test_tiny_float_rounds_to_zero(self, calc):
        # 3.33e-21 has a 20-decimal-place-or-finer expansion, so rounding to
        # 20 places genuinely changes it to 0 (no shortcut no-op).
        assert calc("=ROUND(10^-20/3, 20)") == 0

    def test_integral_float_rounds_to_int(self, calc):
        # digits <= 0 must yield an int even for integral floats.
        result = calc("=ROUND(10000000000000000.0, 0)")
        assert result == 10000000000000000
        assert isinstance(result, int)

    def test_arity_mismatch(self, calc):
        assert calc("=ROUND()") == "#VALUE!"
        assert calc("=ROUND(1, 2, 3)") == "#VALUE!"

    def test_propagates_error(self, sheet):
        sheet.set_cell("B1", "=1/0")
        sheet.set_cell("A1", "=ROUND(B1, 2)")
        assert sheet.get_value("A1") == CellError("#DIV/0!")


class TestConcat:
    def test_literals(self, calc):
        assert calc('=CONCAT("a", "b", "c")') == "abc"

    def test_numbers_as_text(self, calc):
        assert calc("=CONCAT(1, 2, 3)") == "123"

    def test_float_formatting(self, calc):
        assert calc("=CONCAT(2.5)") == "2.5"
        assert calc("=CONCAT(3.0)") == "3"
        assert calc("=CONCAT(-4)") == "-4"

    def test_bools_as_text(self, calc):
        assert calc("=CONCAT(TRUE, FALSE)") == "TRUEFALSE"

    def test_mixed(self, calc):
        assert calc('=CONCAT("x", 1, "y", 2.5)') == "x1y2.5"

    def test_cells(self, sheet):
        fill(sheet, {"B1": "foo", "B2": 42})
        sheet.set_cell("A1", "=CONCAT(B1, B2)")
        assert sheet.get_value("A1") == "foo42"

    def test_range_row_major_order(self, sheet):
        fill(sheet, {"A1": 1, "B1": 2, "A2": 3, "B2": 4})
        sheet.set_cell("Z1", "=CONCAT(A1:B2)")
        assert sheet.get_value("Z1") == "1234"

    def test_empty_cells_are_empty_string(self, sheet):
        sheet.set_cell("A1", "=CONCAT(B1, C1)")
        assert sheet.get_value("A1") == ""
        sheet.set_cell("B1", "x")
        assert sheet.get_value("A1") == "x"

    def test_empty_range(self, sheet):
        sheet.set_cell("A1", "=CONCAT(B1:B2)")
        assert sheet.get_value("A1") == ""

    def test_no_args(self, calc):
        assert calc("=CONCAT()") == ""

    def test_propagates_error(self, sheet):
        sheet.set_cell("B1", "=1/0")
        sheet.set_cell("A1", "=CONCAT(B1, 'x')".replace("'x'", '"x"'))
        assert sheet.get_value("A1") == CellError("#DIV/0!")


class TestUnknownFunctions:
    def test_unknown_function(self, calc):
        assert calc("=FOO(1)") == "#NAME?"
        assert calc("=SUMM(1, 2)") == "#NAME?"
        assert calc("=sum_(1)") == "#SYNTAX!"  # underscore is not lexable

    def test_reference_like_function_name(self, calc):
        # "A1" is a cell reference, not a function name
        assert calc("=A1(2)") == "#NAME?"

    def test_case_insensitive_names(self, calc):
        assert calc("=max(1, 2)") == 2
        assert calc("=Min(3, 1)") == 1
        assert calc("=count(1, 2)") == 2
        assert calc("=If(TRUE, 1, 2)") == 1

    def test_bare_unknown_name(self, calc):
        assert calc("=FOO") == "#NAME?"

    def test_name_that_is_not_a_reference(self, calc):
        assert calc("=A1B") == "#NAME?"
