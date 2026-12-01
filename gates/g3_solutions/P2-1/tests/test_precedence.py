"""Operator precedence, associativity and comparison semantics."""

from __future__ import annotations

from sheetengine import CellError


class TestPrecedence:
    def test_mul_before_add(self, calc):
        assert calc("=2+3*4") == 14

    def test_parentheses_override(self, calc):
        assert calc("=(2+3)*4") == 20

    def test_div_before_add(self, calc):
        assert calc("=10+30/5") == 16

    def test_sub_left_associative(self, calc):
        assert calc("=10-2-3") == 5

    def test_div_left_associative(self, calc):
        assert calc("=100/5/2") == 10
        assert calc("=10/4/5") == 0.5

    def test_pow_right_associative(self, calc):
        assert calc("=2^3^2") == 512

    def test_pow_before_mul(self, calc):
        assert calc("=2*3^2") == 18

    def test_unary_binds_tighter_than_pow(self, calc):
        # Spec precedence list puts unary above exponentiation:
        # -2^2 parses as (-2)^2.
        assert calc("=-2^2") == 4

    def test_signed_exponent(self, calc):
        assert calc("=2^-3") == 0.125

    def test_pow_result_is_bounded(self, calc):
        # 9^(9^9) would be a billion-digit integer; the engine refuses to
        # build it rather than hang, and reports a value error.
        assert calc("=9^9^9") == CellError("#VALUE!")

    def test_large_but_finite_pow_is_fine(self, calc):
        assert calc("=2^100") == 2**100

    def test_double_negation(self, calc):
        assert calc("=--5") == 5

    def test_unary_plus(self, calc):
        assert calc("=+5") == 5
        assert calc("=+(2+3)") == 5

    def test_unary_neg_paren(self, calc):
        assert calc("=-(2+3)") == -5

    def test_unary_with_cell(self, calc):
        import sheetengine

        s = sheetengine.Spreadsheet()
        s.set_cell("A1", 7)
        s.set_cell("B1", "=-A1")
        assert s.get_value("B1") == -7
        s.set_cell("A1", -7)
        assert s.get_value("B1") == 7

    def test_mixed_expression(self, calc):
        assert calc("=2+3*4^2-10/5") == 2 + 3 * 16 - 2
        assert calc("=(1+2)*(3+4)^2") == 3 * 49

    def test_comparison_lowest_precedence(self, calc):
        assert calc("=1<2+1") is True
        assert calc("=2+2=4") is True
        assert calc("=2*3>4") is True


class TestIntegerVsFloatArithmetic:
    def test_int_plus_int(self, calc):
        assert calc("=1+2") == 3
        assert isinstance(calc("=1+2"), int)

    def test_float_involvement_yields_float(self, calc):
        assert calc("=1+2.0") == 3.0
        assert isinstance(calc("=1+2.0"), float)

    def test_int_division_exact(self, calc):
        assert calc("=4/2") == 2
        assert isinstance(calc("=4/2"), int)

    def test_int_division_inexact(self, calc):
        assert calc("=5/2") == 2.5
        assert isinstance(calc("=5/2"), float)

    def test_negative_int_division_exact(self, calc):
        assert calc("=-7/7") == -1
        assert isinstance(calc("=-7/7"), int)

    def test_float_division(self, calc):
        assert calc("=0.5/0.25") == 2.0

    def test_float_accumulation_is_float(self, calc):
        assert calc("=0.1+0.2") == 0.30000000000000004

    def test_pow_ints_stay_int(self, calc):
        assert calc("=2^10") == 1024
        assert isinstance(calc("=2^10"), int)

    def test_pow_float_result(self, calc):
        assert calc("=2.5^2") == 6.25
        assert calc("=9^0.5") == 3.0

    def test_mul_int(self, calc):
        assert calc("=6*7") == 42
        assert isinstance(calc("=6*7"), int)


class TestComparisons:
    def test_equality(self, calc):
        assert calc("=1=1") is True
        assert calc("=1=2") is False

    def test_not_equality(self, calc):
        assert calc("=1<>2") is True
        assert calc("=1<>1") is False
        assert calc("=1!=2") is True
        assert calc("=1!=1") is False

    def test_ordering(self, calc):
        assert calc("=1<2") is True
        assert calc("=2<1") is False
        assert calc("=1<=1") is True
        assert calc("=2<=1") is False
        assert calc("=2>1") is True
        assert calc("=1>2") is False
        assert calc("=1>=1") is True
        assert calc("=2>=1") is True
        assert calc("=1>=2") is False

    def test_float_comparison(self, calc):
        assert calc("=1.5>1.2") is True
        assert calc("=1.5<2") is True

    def test_string_comparison_case_sensitive(self, calc):
        assert calc('="abc"="abc"') is True
        assert calc('="abc"="ABC"') is False
        assert calc('="a"<"b"') is True
        assert calc('="b"="a"') is False

    def test_chained_comparison_is_syntax_error(self, calc):
        assert calc("=1<2<3") == "#SYNTAX!"
        assert calc("=1=1=1") == "#SYNTAX!"

    def test_comparison_result_is_not_numeric(self, calc):
        import sheetengine

        s = sheetengine.Spreadsheet()
        s.set_cell("A1", "=(1<2)+1")
        assert s.get_value("A1") == "#VALUE!"

    def test_cross_type_comparison_is_false(self, calc):
        # number vs string, number vs bool, string vs bool
        assert calc('=1="a"') is False
        assert calc('=1="1"') is False
        assert calc('=1=TRUE') is False
        assert calc('="a"=TRUE') is False

    def test_cross_type_neq_is_true(self, calc):
        assert calc('=1<>"a"') is True
        assert calc('=1<>TRUE') is True
        assert calc('="a"<>TRUE') is True

    def test_cross_type_ordering_is_false(self, calc):
        assert calc('=1<"a"') is False
        assert calc('=1>"a"') is False
