"""Hidden evaluation tests for Problem 3 (sheetengine from scratch)."""

import pytest

from sheetengine import CellError, Spreadsheet


def test_eval_literals_and_case_insensitivity():
    s = Spreadsheet()
    s.set_cell("a1", 10)
    s.set_cell("B2", 2.5)
    s.set_cell("aa10", "hello")
    assert s.get_value("A1") == 10
    assert s.get_value("b2") == 2.5
    assert s.get_value("AA10") == "hello"
    assert s.get_value("Z99") is None
    assert s.get_formula("A1") == 10


def test_eval_invalid_cell_refs():
    s = Spreadsheet()
    for bad in ("", "1A", "A0", "A-1", "123", "A 1"):
        with pytest.raises(ValueError):
            s.set_cell(bad, 1)


def test_eval_operator_precedence_and_right_assoc_power():
    s = Spreadsheet()
    s.set_cell("A1", "=2 + 3 * 4")
    s.set_cell("A2", "=(2 + 3) * 4")
    s.set_cell("A3", "=2 ^ 3 ^ 2")
    s.set_cell("A4", "=-3 + 10")
    s.set_cell("A5", "=-(2 + 3) * 2")
    assert s.get_value("A1") == 14
    assert s.get_value("A2") == 20
    assert s.get_value("A3") == 512
    assert s.get_value("A4") == 7
    assert s.get_value("A5") == -10


def test_eval_reactive_diamond_dependencies():
    s = Spreadsheet()
    s.set_cell("A1", 5)
    s.set_cell("B1", "=A1 * 2")
    s.set_cell("C1", "=A1 + 3")
    s.set_cell("D1", "=B1 + C1")
    assert s.get_value("D1") == 18

    s.set_cell("A1", 10)
    assert s.get_value("B1") == 20
    assert s.get_value("C1") == 13
    assert s.get_value("D1") == 33

    assert s.get_dependencies("D1") == {"B1", "C1"}
    assert s.get_dependents("A1") == {"B1", "C1"}


def test_eval_ranges_and_aggregate_functions():
    s = Spreadsheet()
    s.set_cell("A1", 10)
    s.set_cell("A2", 20)
    s.set_cell("A3", "ignored")
    s.set_cell("B1", 30)
    s.set_cell("B2", 40)
    # B3 is empty

    s.set_cell("C1", "=SUM(A1:B3)")
    s.set_cell("C2", "=AVG(A1:B3)")
    s.set_cell("C3", "=MIN(A1:B3)")
    s.set_cell("C4", "=MAX(A1:B3)")
    s.set_cell("C5", "=COUNT(A1:B3)")
    s.set_cell("C6", "=AVERAGE(A1, B2)")

    assert s.get_value("C1") == 100
    assert s.get_value("C2") == 25
    assert s.get_value("C3") == 10
    assert s.get_value("C4") == 40
    assert s.get_value("C5") == 4
    assert s.get_value("C6") == 25
    assert s.get_dependencies("C1") == {"A1", "A2", "A3", "B1", "B2", "B3"}

    # Reactivity through range
    s.set_cell("B3", 50)
    assert s.get_value("C1") == 150
    assert s.get_value("C5") == 5


def test_eval_if_short_circuit_and_comparisons():
    s = Spreadsheet()
    s.set_cell("A1", 0)
    s.set_cell("B1", "=IF(A1 = 0, 0, 100 / A1)")
    assert s.get_value("B1") == 0

    s.set_cell("A1", 4)
    assert s.get_value("B1") == 25

    s.set_cell("C1", '=IF(B1 >= 25, CONCAT("ok:", B1), "low")')
    assert s.get_value("C1") in ("ok:25", "ok:25.0")


def test_eval_abs_round_concat():
    s = Spreadsheet()
    s.set_cell("A1", "=ABS(-7.5)")
    s.set_cell("A2", "=ROUND(3.14159, 2)")
    s.set_cell("A3", '=CONCAT("hi", " ", "there")')
    assert s.get_value("A1") == 7.5
    assert s.get_value("A2") == 3.14
    assert s.get_value("A3") == "hi there"


def test_eval_errors_and_propagation():
    s = Spreadsheet()
    s.set_cell("A1", "=10 / 0")
    s.set_cell("A2", "=A1 + 5")
    s.set_cell("A3", "=UNKNOWN_FN(1)")
    s.set_cell("A4", "=1 + * 2")
    s.set_cell("A5", '="text" + 5')

    assert s.get_value("A1") == CellError("#DIV/0!")
    assert str(s.get_value("A1")) == "#DIV/0!"
    assert s.get_value("A2") == CellError("#DIV/0!")
    assert s.get_value("A3") == CellError("#NAME?")
    assert s.get_value("A4") == CellError("#SYNTAX!")
    assert s.get_value("A5") == CellError("#VALUE!")


def test_eval_cycle_detection_and_recovery():
    s = Spreadsheet()
    s.set_cell("A1", "=B1 + 1")
    s.set_cell("B1", "=C1 + 1")
    s.set_cell("C1", "=A1 + 1")
    s.set_cell("D1", "=A1 * 2")

    for ref in ("A1", "B1", "C1", "D1"):
        assert s.get_value(ref) == CellError("#CYCLE!")

    # Break the cycle -> everything must recover!
    s.set_cell("C1", 10)
    assert s.get_value("C1") == 10
    assert s.get_value("B1") == 11
    assert s.get_value("A1") == 12
    assert s.get_value("D1") == 24


def test_eval_self_cycle_and_clear():
    s = Spreadsheet()
    s.set_cell("A1", "=A1 + 1")
    assert s.get_value("A1") == CellError("#CYCLE!")

    s.clear_cell("A1")
    assert s.get_value("A1") is None
    assert s.get_formula("A1") is None
    assert s.get_dependencies("A1") == set()
