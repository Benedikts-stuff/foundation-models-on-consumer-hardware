import pytest

from sheetengine import CellError, Spreadsheet  # noqa: F401 (fixture in conftest)

INVALID_REFS = ["1A", "A0", "", "A-1", "A", "1", "A1B2", "AB0", "A 1", "A1\n"]


class TestLiterals:
    def test_int(self, sheet):
        sheet.set_cell("A1", 42)
        assert sheet.get_value("A1") == 42
        assert isinstance(sheet.get_value("A1"), int)

    def test_float(self, sheet):
        sheet.set_cell("A1", 3.14)
        assert sheet.get_value("A1") == 3.14

    def test_bool(self, sheet):
        sheet.set_cell("A1", True)
        assert sheet.get_value("A1") is True
        sheet.set_cell("A1", False)
        assert sheet.get_value("A1") is False

    def test_string(self, sheet):
        sheet.set_cell("A1", "hello")
        assert sheet.get_value("A1") == "hello"

    def test_empty_string_is_not_none(self, sheet):
        sheet.set_cell("A1", "")
        assert sheet.get_value("A1") == ""
        assert sheet.get_formula("A1") == ""

    def test_get_formula_returns_stored_literal(self, sheet):
        sheet.set_cell("A1", 7)
        assert sheet.get_formula("A1") == 7
        sheet.set_cell("A2", "text")
        assert sheet.get_formula("A2") == "text"

    def test_unset_cell_is_none(self, sheet):
        assert sheet.get_value("Z9") is None
        assert sheet.get_formula("Z9") is None


class TestCellRefs:
    def test_case_insensitive(self, sheet):
        sheet.set_cell("a1", 1)
        assert sheet.get_value("A1") == 1
        sheet.set_cell("A1", 2)
        assert sheet.get_value("a1") == 2

    def test_multi_letter_columns(self, sheet):
        sheet.set_cell("aa10", 5)
        assert sheet.get_value("AA10") == 5
        assert sheet.get_formula("aa10") == 5
        sheet.set_cell("AB1", 1)
        sheet.set_cell("AC1", 2)
        assert sheet.get_value("ab1") == 1
        assert sheet.get_value("ac1") == 2

    @pytest.mark.parametrize("ref", INVALID_REFS)
    def test_invalid_refs_raise(self, sheet, ref):
        with pytest.raises(ValueError):
            sheet.set_cell(ref, 1)

    def test_invalid_ref_leaves_sheet_unchanged(self, sheet):
        sheet.set_cell("A1", 1)
        with pytest.raises(ValueError):
            sheet.set_cell("1A", 2)
        assert sheet.get_value("A1") == 1

    def test_non_string_ref_raises(self, sheet):
        with pytest.raises(ValueError):
            sheet.set_cell(None, 1)

    def test_unsupported_value_type_raises(self, sheet):
        with pytest.raises(TypeError):
            sheet.set_cell("A1", [1, 2])


class TestClearing:
    def test_set_none_clears(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("A1", None)
        assert sheet.get_value("A1") is None
        assert sheet.get_formula("A1") is None

    def test_clear_cell(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.clear_cell("A1")
        assert sheet.get_value("A1") is None
        assert sheet.get_formula("A1") is None

    def test_clear_case_insensitive(self, sheet):
        sheet.set_cell("a1", 5)
        sheet.clear_cell("A1")
        assert sheet.get_value("a1") is None

    def test_clear_missing_is_noop(self, sheet):
        sheet.clear_cell("A1")
        assert sheet.get_value("A1") is None

    def test_clear_invalid_ref_raises(self, sheet):
        with pytest.raises(ValueError):
            sheet.clear_cell("1A")

    def test_overwrite_literal_with_formula_and_back(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=A1*2")
        assert sheet.get_value("B1") == 10
        sheet.set_cell("B1", 7)
        assert sheet.get_value("B1") == 7
        assert sheet.get_formula("B1") == 7
        sheet.set_cell("B1", "=A1+1")
        assert sheet.get_value("B1") == 6


class TestFormulaStorage:
    def test_get_formula_returns_formula_verbatim(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=a1 + 1")
        assert sheet.get_formula("B1") == "=a1 + 1"
        assert sheet.get_value("B1") == 2

    def test_plain_string_is_literal(self, sheet):
        sheet.set_cell("A1", "5+2")
        assert sheet.get_value("A1") == "5+2"

    def test_formula_evaluation_does_not_crash_on_errors(self, sheet):
        sheet.set_cell("A1", "=1 + * 2")
        assert sheet.get_value("A1") == CellError("#SYNTAX!")
        assert sheet.get_formula("A1") == "=1 + * 2"
