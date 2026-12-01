"""Regression tests: pathological formulas must never crash the engine."""

import pytest

from sheetengine import CellError


class TestTokenizerHardening:
    def test_unicode_superscript_digit_is_syntax_error(self, sheet):
        sheet.set_cell("A1", "=2\u00b2")  # '2²'
        assert sheet.get_value("A1") == CellError("#SYNTAX!")

    def test_5000_digit_literal_is_syntax_error(self, sheet):
        sheet.set_cell("A1", "=" + "9" * 5000)
        assert sheet.get_value("A1") == CellError("#SYNTAX!")

    def test_5000_digit_row_is_syntax_error(self, sheet):
        sheet.set_cell("A1", "=A" + "1" * 5000)
        assert sheet.get_value("A1") == CellError("#SYNTAX!")

    def test_unicode_letter_reference_is_name_error(self, sheet):
        # 'á1' is not a valid (ASCII) cell reference, so it parses as a name
        sheet.set_cell("A1", "=\u00e11+1")
        assert sheet.get_value("A1") == CellError("#NAME?")

    def test_public_api_huge_row_raises_value_error(self, sheet):
        with pytest.raises(ValueError):
            sheet.set_cell("A" + "1" * 5000, 5)


class TestNumericOverflow:
    def test_very_large_int_division_does_not_crash(self, sheet):
        sheet.set_cell("A1", "=10^400/1")
        assert sheet.get_value("A1") == CellError("#VALUE!")

    def test_avg_of_very_large_int_does_not_crash(self, sheet):
        sheet.set_cell("A1", "=AVG(10^400)")
        assert sheet.get_value("A1") == CellError("#VALUE!")

    def test_round_of_very_large_int_is_exact(self, sheet):
        sheet.set_cell("A1", "=ROUND(10^40, 0)")
        assert sheet.get_value("A1") == 10**40
        sheet.set_cell("A1", "=ROUND(10^40, -5)")
        assert sheet.get_value("A1") == 10**40
        sheet.set_cell("A1", "=ROUND(12345, -2)")
        assert sheet.get_value("A1") == 12300
        sheet.set_cell("A1", "=ROUND(-12345, -2)")
        assert sheet.get_value("A1") == -12300

    def test_round_huge_float_does_not_crash(self, sheet):
        # 350 nines -> inf; scientific notation is not part of the language
        sheet.set_cell("A1", "=ROUND(" + "9" * 349 + ".9, 0)")
        assert sheet.get_value("A1") == CellError("#VALUE!")


class TestRecursionLimits:
    def test_very_long_expression_does_not_crash(self, sheet):
        sheet.set_cell("A1", "=" + "+".join(["1"] * 100000))
        value = sheet.get_value("A1")
        assert value == 100000 or value == CellError("#SYNTAX!")

    def test_deeply_nested_parens_do_not_crash(self, sheet):
        sheet.set_cell("A1", "=" + "("*100000 + "1" + ")"*100000)
        value = sheet.get_value("A1")
        assert value == 1 or value == CellError("#SYNTAX!")

    def test_recursion_error_cell_keeps_formula_and_no_deps(self, sheet):
        sheet.set_cell("A1", "=" + "("*100000 + "1" + ")"*100000)
        assert sheet.get_formula("A1").startswith("=" + "("*10)
        assert sheet.get_dependencies("A1") == set()
