import pytest

from sheetengine import CellError


class TestLiterals:
    def test_int_literal(self, sheet):
        sheet.set_cell("A1", "=42")
        assert sheet.get_value("A1") == 42
        assert isinstance(sheet.get_value("A1"), int)

    def test_float_literal(self, sheet):
        sheet.set_cell("A1", "=3.14")
        assert sheet.get_value("A1") == 3.14

    def test_bool_literals_case_insensitive(self, sheet):
        for formula in ("=TRUE", "=true", "=True"):
            sheet.set_cell("A1", formula)
            assert sheet.get_value("A1") is True
        for formula in ("=FALSE", "=false", "=False"):
            sheet.set_cell("A1", formula)
            assert sheet.get_value("A1") is False

    def test_string_literal(self, sheet):
        sheet.set_cell("A1", '="hello"')
        assert sheet.get_value("A1") == "hello"

    def test_empty_string_literal(self, sheet):
        sheet.set_cell("A1", '=""')
        assert sheet.get_value("A1") == ""

    def test_string_double_quote_escape(self, sheet):
        sheet.set_cell("A1", '=""""')
        assert sheet.get_value("A1") == '"'
        sheet.set_cell("A1", '="say ""hi"""')
        assert sheet.get_value("A1") == 'say "hi"'

    def test_string_backslash_quote_escape(self, sheet):
        sheet.set_cell("A1", '="a\\"b"')
        assert sheet.get_value("A1") == 'a"b'


class TestNames:
    def test_bare_identifier_is_name_error(self, sheet):
        sheet.set_cell("A1", "=FOO")
        assert sheet.get_value("A1") == CellError("#NAME?")

    def test_function_name_without_parens_is_name_error(self, sheet):
        sheet.set_cell("A1", "=SUM")
        assert sheet.get_value("A1") == CellError("#NAME?")


class TestSyntaxErrors:
    @pytest.mark.parametrize(
        "formula",
        [
            "=",
            "=   ",
            "=1 + * 2",
            "=(1 + 2",
            "=1 2",
            "=( )",
            "=)",
            "=1+",
            "=1-",
            "=*",
            "=A1:",
            "=A1:B",
            "=SUM(A1:)",
            "=SUM(1",
            "=SUM(1,)",
            "=1A",
            "=.5",
            "=5.",
            "=1 ; 2",
            "=A0+1",
            "=A1:B2",
            '="abc',
            '="a\\',
        ],
    )
    def test_syntax_error_yields_error_value(self, sheet, formula):
        sheet.set_cell("A1", formula)
        assert sheet.get_value("A1") == CellError("#SYNTAX!")

    def test_syntax_error_does_not_crash_dependents(self, sheet):
        sheet.set_cell("A1", "=1 + * 2")
        sheet.set_cell("B1", "=A1+1")
        assert sheet.get_value("B1") == CellError("#SYNTAX!")
        sheet.set_cell("A1", "=1+1")
        assert sheet.get_value("B1") == 3
