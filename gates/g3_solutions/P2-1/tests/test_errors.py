"""Error codes: #SYNTAX!, #REF!, #NAME?, #VALUE!, #DIV/0! and propagation."""

from __future__ import annotations

import pytest

from sheetengine import CellError, Spreadsheet


class TestSyntaxErrors:
    @pytest.mark.parametrize(
        "formula",
        [
            "=1 + * 2",
            "=(1 + 2",
            "=(1 + 2))",
            "=1 +",
            "=+ 1 *",
            "=1 2",
            "=(1, 2)",
            "=1 & 2",
            "=@1",
            "=.",
            "=1.2.3",
            "=:",
            "=5 5",
            "=\u00b2",  # superscript two: not an ASCII digit
            "=1+\u00b2",
            "=1<2<3",
            "=SUM(1,",
            "=(1)(2)",
            "=A1 B2",
        ],
    )
    def test_syntax_error_codes(self, sheet, formula):
        sheet.set_cell("A1", formula)
        assert sheet.get_value("A1") == CellError("#SYNTAX!")
        # the raw formula text is still stored
        assert sheet.get_formula("A1") == formula

    def test_empty_formula(self, sheet):
        sheet.set_cell("A1", "=")
        assert sheet.get_value("A1") == CellError("#SYNTAX!")

    def test_whitespace_only_formula(self, sheet):
        sheet.set_cell("A1", "=   ")
        assert sheet.get_value("A1") == CellError("#SYNTAX!")

    def test_deeply_nested_parentheses(self, sheet):
        # Must not raise RecursionError out of set_cell.
        sheet.set_cell("A1", "=" + "(" * 3000 + "1" + ")" * 3000)
        assert sheet.get_value("A1") == CellError("#SYNTAX!")

    def test_syntax_error_does_not_poison_dependents(self, sheet):
        sheet.set_cell("B1", 5)
        sheet.set_cell("A1", "=B1 + 1")
        assert sheet.get_value("A1") == 6
        sheet.set_cell("A1", "=B1 +")  # becomes #SYNTAX!
        assert sheet.get_value("A1") == CellError("#SYNTAX!")
        sheet.set_cell("A1", "=B1 + 1")  # fixed: recovers
        assert sheet.get_value("A1") == 6

    def test_formula_with_syntax_error_has_no_deps(self, sheet):
        sheet.set_cell("A1", "=B1 + * 2")
        assert sheet.get_dependencies("A1") == set()
        assert sheet.get_dependents("B1") == set()


class TestBadReferences:
    def test_row_zero(self, calc):
        assert calc("=A0 + 1") == "#REF!"

    def test_colon_before_bad_ref(self, calc):
        assert calc("=A1:A0") == "#REF!"

    def test_colon_then_non_ref(self, calc):
        assert calc("=A1:B") == "#REF!"
        assert calc("=A1:5") == "#SYNTAX!"

    def test_out_of_bounds_row(self, calc):
        assert calc("=A1048577") == "#REF!"

    def test_out_of_bounds_column(self, calc):
        assert calc("=XFE1") == "#REF!"

    def test_in_bounds_extremes_work(self, calc):
        assert calc("=A1048576 + 1") == 1  # empty cell counts as 0
        assert calc("=XFD1 + 1") == 1

    def test_bad_ref_inside_function(self, calc):
        assert calc("=SUM(A0)") == "#REF!"
        assert calc("=SUM(A0:A5)") == "#REF!"

    def test_bad_ref_does_not_crash_and_stores_formula(self, sheet):
        sheet.set_cell("A1", "=A0")
        assert sheet.get_value("A1") == CellError("#REF!")
        assert sheet.get_formula("A1") == "=A0"


class TestTypeMismatches:
    def test_string_plus_number(self, calc):
        assert calc('="abc" + 5') == CellError("#VALUE!")

    def test_string_times_number(self, calc):
        assert calc('="abc" * 5') == CellError("#VALUE!")

    def test_string_divided(self, calc):
        assert calc('="abc" / 5') == CellError("#VALUE!")

    def test_bool_arithmetic(self, calc):
        assert calc("=TRUE + 1") == CellError("#VALUE!")
        assert calc("=FALSE - 2") == CellError("#VALUE!")

    def test_unary_on_string(self, calc):
        assert calc('=-"abc"') == CellError("#VALUE!")

    def test_empty_in_arithmetic_is_zero(self, calc):
        # a fresh cell A2 is empty
        assert calc2("=A2 + 5") == 5
        assert calc2("=A2 * 3") == 0
        assert calc2("=-A2") == 0


def calc2(formula: str):
    s = Spreadsheet()
    s.set_cell("A1", formula)
    return s.get_value("A1")


class TestDivisionByZero:
    def test_int_div_zero(self, calc):
        assert calc("=1/0") == CellError("#DIV/0!")

    def test_float_div_zero(self, calc):
        assert calc("=1/0.0") == CellError("#DIV/0!")

    def test_zero_over_zero(self, calc):
        assert calc("=0/0") == CellError("#DIV/0!")

    def test_div_zero_from_cell(self, sheet):
        sheet.set_cell("A1", 0)
        sheet.set_cell("B1", "=1/A1")
        assert sheet.get_value("B1") == CellError("#DIV/0!")
        sheet.set_cell("A1", 4)
        assert sheet.get_value("B1") == 0.25

    def test_negative_zero_is_zero(self, calc):
        assert calc("=5/-0") == CellError("#DIV/0!")

    def test_power_zero_negative_exponent(self, calc):
        assert calc("=0^-1") == CellError("#DIV/0!")


class TestErrorPropagation:
    def test_binary_propagates(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=A1 + 1")
        assert sheet.get_value("B1") == CellError("#DIV/0!")
        sheet.set_cell("C1", "=A1 * 2")
        assert sheet.get_value("C1") == CellError("#DIV/0!")

    def test_propagation_is_transitive(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=A1 + 1")
        sheet.set_cell("C1", "=B1 + 1")
        sheet.set_cell("D1", "=C1 + 1")
        assert sheet.get_value("C1") == CellError("#DIV/0!")
        assert sheet.get_value("D1") == CellError("#DIV/0!")

    def test_comparison_with_error(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=A1 > 5")
        assert sheet.get_value("B1") == CellError("#DIV/0!")

    def test_recovery_after_fix(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=A1 + 1")
        sheet.set_cell("C1", "=B1 * 2")
        assert sheet.get_value("C1") == CellError("#DIV/0!")
        sheet.set_cell("A1", 5)
        assert sheet.get_value("B1") == 6
        assert sheet.get_value("C1") == 12

    def test_first_error_wins_left_to_right(self, sheet):
        sheet.set_cell("B1", '=1/0')
        sheet.set_cell("C1", '="a" + 1')
        sheet.set_cell("A1", "=B1 + C1")
        assert sheet.get_value("A1") == CellError("#DIV/0!")
        sheet.set_cell("A1", "=C1 + B1")
        assert sheet.get_value("A1") == CellError("#VALUE!")

    def test_error_in_untaken_if_branch_is_suppressed(self, sheet):
        sheet.set_cell("A1", 0)
        sheet.set_cell("B1", "=IF(A1=0, 0, 1/A1)")
        assert sheet.get_value("B1") == 0

    def test_error_in_taken_if_branch_propagates(self, sheet):
        sheet.set_cell("A1", 0)
        sheet.set_cell("B1", "=IF(A1=0, 1/A1, 0)")
        assert sheet.get_value("B1") == CellError("#DIV/0!")
