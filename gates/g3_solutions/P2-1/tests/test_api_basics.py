"""Basic API behavior: literals, clearing, references, case-insensitivity."""

from __future__ import annotations

import pytest

from sheetengine import CellError


class TestLiterals:
    def test_int(self, sheet):
        sheet.set_cell("A1", 42)
        assert sheet.get_value("A1") == 42
        assert isinstance(sheet.get_value("A1"), int)

    def test_float(self, sheet):
        sheet.set_cell("A1", 3.14)
        assert sheet.get_value("A1") == 3.14
        assert isinstance(sheet.get_value("A1"), float)

    def test_bool(self, sheet):
        sheet.set_cell("A1", True)
        assert sheet.get_value("A1") is True
        sheet.set_cell("A1", False)
        assert sheet.get_value("A1") is False

    def test_string(self, sheet):
        sheet.set_cell("A1", "hello")
        assert sheet.get_value("A1") == "hello"

    def test_string_with_equals_is_literal(self, sheet):
        # Only strings *starting* with "=" are formulas.
        sheet.set_cell("A1", "A1 + 1")
        assert sheet.get_value("A1") == "A1 + 1"
        assert sheet.get_formula("A1") == "A1 + 1"

    def test_negative_and_zero(self, sheet):
        sheet.set_cell("A1", -7)
        assert sheet.get_value("A1") == -7
        sheet.set_cell("A1", 0)
        assert sheet.get_value("A1") == 0

    def test_unsupported_type_raises(self, sheet):
        with pytest.raises(TypeError):
            sheet.set_cell("A1", [1, 2, 3])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            sheet.set_cell("A1", object())  # type: ignore[arg-type]


class TestGetters:
    def test_get_value_unset(self, sheet):
        assert sheet.get_value("A1") is None

    def test_get_formula_unset(self, sheet):
        assert sheet.get_formula("A1") is None

    def test_get_formula_returns_raw_input(self, sheet):
        sheet.set_cell("A1", "=B1 + 1")
        assert sheet.get_formula("A1") == "=B1 + 1"
        sheet.set_cell("A2", 5)
        assert sheet.get_formula("A2") == 5
        sheet.set_cell("A3", "text")
        assert sheet.get_formula("A3") == "text"
        sheet.set_cell("A4", True)
        assert sheet.get_formula("A4") is True

    def test_get_value_returns_error_objects(self, sheet):
        sheet.set_cell("A1", "=1/0")
        value = sheet.get_value("A1")
        assert isinstance(value, CellError)
        assert value == CellError("#DIV/0!")

    def test_getters_accept_case_insensitive_refs(self, sheet):
        sheet.set_cell("a1", 1)
        assert sheet.get_value("A1") == 1
        assert sheet.get_value("a1") == 1
        sheet.set_cell("B2", "=a1 + 1")
        assert sheet.get_value("b2") == 2
        assert sheet.get_value("B2") == 2
        assert sheet.get_formula("a1") == 1
        sheet.set_cell("A1", "=B2")
        assert sheet.get_dependencies("a1") == {"B2"}
        sheet.set_cell("b2", 3)
        assert sheet.get_dependents("b2") == {"A1"}

    def test_getters_reject_invalid_refs(self, sheet):
        for ref in ("1A", "A0", "", "A-1"):
            with pytest.raises(ValueError):
                sheet.get_value(ref)
            with pytest.raises(ValueError):
                sheet.get_formula(ref)
            with pytest.raises(ValueError):
                sheet.get_dependencies(ref)
            with pytest.raises(ValueError):
                sheet.get_dependents(ref)
            with pytest.raises(ValueError):
                sheet.clear_cell(ref)


class TestSetCellReferences:
    @pytest.mark.parametrize(
        "ref",
        ["1A", "A0", "", "A-1", "A1B", "AAAA1", "A", "1", "A1 ", "A.1", "A1.2"],
    )
    def test_invalid_refs_raise_value_error(self, sheet, ref):
        if ref == "A1 ":
            # trailing whitespace is tolerated by normalization
            sheet.set_cell(ref, 1)
            assert sheet.get_value("A1") == 1
            return
        with pytest.raises(ValueError):
            sheet.set_cell(ref, 1)

    @pytest.mark.parametrize("ref", ["A1", "a1", "AA10", "aa10", "ZZ99", "XFD1"])
    def test_valid_refs(self, sheet, ref):
        sheet.set_cell(ref, 7)
        assert sheet.get_value(ref) == 7
        sheet.set_cell(ref, None)
        assert sheet.get_value(ref) is None


class TestClear:
    def test_clear_removes_value(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.clear_cell("A1")
        assert sheet.get_value("A1") is None
        assert sheet.get_formula("A1") is None

    def test_clear_none_semantics(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("A1", None)
        assert sheet.get_value("A1") is None

    def test_clear_nonexistent_is_noop(self, sheet):
        sheet.clear_cell("Q9")  # must not raise
        assert sheet.get_value("Q9") is None

    def test_clear_formula_updates_dependents(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=A1 * 2")
        assert sheet.get_value("B1") == 10
        sheet.clear_cell("A1")
        assert sheet.get_value("B1") == 0  # empty behaves as 0

    def test_clear_removes_dependency_edges(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=A1 + 1")
        assert sheet.get_dependents("A1") == {"B1"}
        sheet.clear_cell("B1")
        assert sheet.get_dependents("A1") == set()
