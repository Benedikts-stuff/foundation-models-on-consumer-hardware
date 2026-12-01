import pytest

from sheetengine import CellError


class TestPrecedenceAndAssociation:
    @pytest.mark.parametrize(
        "formula,expected",
        [
            ("=1+1", 2),
            ("=5-2", 3),
            ("=3*4", 12),
            ("=10/4", 2.5),
            ("=1/4", 0.25),
            ("=10/2", 5),
            ("=2+3*4", 14),
            ("=2*3+4", 10),
            ("=(2+3)*4", 20),
            ("=10-3-2", 5),
            ("=100/10/2", 5),
            ("=2+3*4-1", 13),
            ("=7-(3+1)", 3),
            ("=2^10", 1024),
            ("=4^0.5", 2),
            ("=2^3^2", 512),  # right-associative
            ("=2*3^2", 18),
            ("=2^3*4", 32),
            ("=2^-3", 0.125),
            ("=-2^2", 4),  # unary binds tighter than ^
            ("=(-2)^2", 4),
            ("=-5", -5),
            ("=+5", 5),
            ("=--5", 5),
            ("=-(2+3)", -5),
            ("=-3", -3),
            ("=2*(3+4)-1^2", 13),
        ],
    )
    def test_arithmetic(self, sheet, formula, expected):
        sheet.set_cell("A1", formula)
        assert sheet.get_value("A1") == expected

    def test_int_results_stay_int(self, sheet):
        sheet.set_cell("A1", "=5+2")
        assert isinstance(sheet.get_value("A1"), int)
        sheet.set_cell("A1", "=2^3")
        assert isinstance(sheet.get_value("A1"), int)
        sheet.set_cell("A1", "=5/2")
        assert isinstance(sheet.get_value("A1"), float)

    def test_cell_reference_in_expression(self, sheet):
        sheet.set_cell("A1", 3)
        sheet.set_cell("B1", "=A1*4")
        assert sheet.get_value("B1") == 12
        sheet.set_cell("A1", 10)
        assert sheet.get_value("B1") == 40


class TestDivisionByZero:
    @pytest.mark.parametrize(
        "formula",
        ["=1/0", "=0/0", "=10/(4-4)", "=5/B1", "=0^-1"],
    )
    def test_div_by_zero(self, sheet, formula):
        # B1 stays empty (behaves as 0) for the 5/B1 case
        sheet.set_cell("A1", formula)
        assert sheet.get_value("A1") == CellError("#DIV/0!")


class TestTypeMismatch:
    @pytest.mark.parametrize(
        "formula",
        [
            '="abc" + 5',
            '=5 + "abc"',
            '="a" - "b"',
            '="a" * 2',
            '="a" / 2',
            '="a" ^ 2',
            '=-"a"',
            '="a" + "b"',
        ],
    )
    def test_type_mismatch_yields_value_error(self, sheet, formula):
        sheet.set_cell("A1", formula)
        assert sheet.get_value("A1") == CellError("#VALUE!")

    def test_complex_result_is_value_error(self, sheet):
        sheet.set_cell("A1", "=(-4)^0.5")
        assert sheet.get_value("A1") == CellError("#VALUE!")


class TestEmptyCells:
    def test_empty_cell_is_zero_in_arithmetic(self, sheet):
        sheet.set_cell("A1", "=B1+5")
        assert sheet.get_value("A1") == 5
        sheet.set_cell("A1", "=B1*C1")
        assert sheet.get_value("A1") == 0
        sheet.set_cell("A1", "=10/B1")
        assert sheet.get_value("A1") == CellError("#DIV/0!")

    def test_referencing_empty_cell_gives_none(self, sheet):
        sheet.set_cell("B1", "=D1")
        assert sheet.get_value("B1") is None

    def test_empty_cell_in_comparison_is_zero(self, sheet):
        sheet.set_cell("A1", "=B1=0")
        assert sheet.get_value("A1") is True
        sheet.set_cell("A1", "=B1=1")
        assert sheet.get_value("A1") is False


class TestBoolArithmetic:
    def test_bools_are_numeric(self, sheet):
        sheet.set_cell("A1", "=TRUE+1")
        assert sheet.get_value("A1") == 2
        sheet.set_cell("A1", "=FALSE*3")
        assert sheet.get_value("A1") == 0
        sheet.set_cell("A1", "=TRUE-TRUE")
        assert sheet.get_value("A1") == 0

    def test_bool_cell_in_arithmetic(self, sheet):
        sheet.set_cell("A1", True)
        sheet.set_cell("B1", "=A1+4")
        assert sheet.get_value("B1") == 5


class TestComparisons:
    @pytest.mark.parametrize(
        "formula,expected",
        [
            ("=1<2", True),
            ("=2<1", False),
            ("=2<=2", True),
            ("=3<=2", False),
            ("=3>2", True),
            ("=2>2", False),
            ("=2>=2", True),
            ("=1>=2", False),
            ("=1=1", True),
            ("=1=2", False),
            ("=1<>2", True),
            ("=1<>1", False),
            ("=1!=2", True),
            ("=1!=1", False),
            ('="a"="a"', True),
            ('="a"="b"', False),
            ('="a"<"b"', True),
            ('="b">"a"', True),
            ('="a"="A"', False),  # case-sensitive
            ('=1<"a"', True),  # numbers rank below strings
            ('=1>"a"', False),
            ("=1<=\"a\"", True),
            ('=2>="a"', False),
        ],
    )
    def test_comparisons_return_bool(self, sheet, formula, expected):
        sheet.set_cell("A1", formula)
        assert sheet.get_value("A1") is expected

    def test_comparison_of_cells(self, sheet):
        sheet.set_cell("A1", 3)
        sheet.set_cell("B1", "=A1<5")
        assert sheet.get_value("B1") is True
        sheet.set_cell("A1", 9)
        assert sheet.get_value("B1") is False


class TestErrorPropagation:
    def test_arithmetic_propagates_error(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=A1+1")
        assert sheet.get_value("B1") == CellError("#DIV/0!")
        sheet.set_cell("C1", "=A1*2")
        assert sheet.get_value("C1") == CellError("#DIV/0!")
        sheet.set_cell("D1", "=-A1")
        assert sheet.get_value("D1") == CellError("#DIV/0!")

    def test_comparison_propagates_error(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=A1=5")
        assert sheet.get_value("B1") == CellError("#DIV/0!")

    def test_error_recovery(self, sheet):
        sheet.set_cell("A1", "=1/0")
        sheet.set_cell("B1", "=A1+1")
        assert sheet.get_value("B1") == CellError("#DIV/0!")
        sheet.set_cell("A1", 1)
        assert sheet.get_value("B1") == 2
