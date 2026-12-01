"""Literals, string escaping, booleans inside formulas."""

from __future__ import annotations


class TestNumericLiterals:
    def test_integer(self, calc):
        assert calc("=42") == 42
        assert isinstance(calc("=42"), int)

    def test_negative_integer(self, calc):
        assert calc("=-42") == -42
        assert isinstance(calc("=-42"), int)

    def test_float(self, calc):
        assert calc("=3.14") == 3.14
        assert isinstance(calc("=3.14"), float)

    def test_float_signs(self, calc):
        assert calc("=-3.5") == -3.5
        assert calc("=+3.5") == 3.5

    def test_big_int(self, calc):
        assert calc("=123456789012345") == 123456789012345


class TestBooleanLiterals:
    def test_true(self, calc):
        assert calc("=TRUE") is True

    def test_false(self, calc):
        assert calc("=FALSE") is False

    def test_case_insensitive(self, calc):
        assert calc("=true") is True
        assert calc("=False") is False
        assert calc("=tRuE") is True

    def test_bool_in_comparison(self, calc):
        assert calc("=TRUE=TRUE") is True
        assert calc("=TRUE=FALSE") is False
        assert calc("=TRUE<>FALSE") is True

    def test_booleans_are_not_numbers(self, calc):
        # Per the engine's type system booleans are not numeric.
        assert calc("=TRUE+1") == "#VALUE!"
        assert calc("=TRUE*2") == "#VALUE!"
        assert calc("=-TRUE") == "#VALUE!"


class TestStringLiterals:
    def test_plain(self, calc):
        assert calc('="hello"') == "hello"

    def test_empty_string(self, calc):
        assert calc('=""') == ""

    def test_double_quote_escape(self, calc):
        assert calc('="say ""hi"""') == 'say "hi"'

    def test_backslash_quote_escape(self, calc):
        assert calc(r'="say \"hi\""') == 'say "hi"'

    def test_backslash_backslash(self, calc):
        assert calc(r'="a\\"') == "a\\"

    def test_escaped_sequencing(self, calc):
        assert calc('="a""b""c"') == 'a"b"c'

    def test_unterminated_string_is_syntax_error(self, calc):
        assert calc('="abc') == "#SYNTAX!"

    def test_string_concat_via_concat(self, calc):
        assert calc('=CONCAT("a", "b", "c")') == "abc"

    def test_string_plus_string_is_type_mismatch(self, calc):
        assert calc('="abc" + "def"') == "#VALUE!"

    def test_string_times_number(self, calc):
        assert calc('="abc" * 2') == "#VALUE!"
