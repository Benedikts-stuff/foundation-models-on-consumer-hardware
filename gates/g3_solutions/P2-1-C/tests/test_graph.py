import pytest

from sheetengine import CellError


class TestDependencies:
    def test_direct_dependencies(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B2", 2)
        sheet.set_cell("C3", "=A1+B2")
        assert sheet.get_dependencies("C3") == {"A1", "B2"}

    def test_range_expansion(self, sheet):
        sheet.set_cell("B1", "=SUM(A1:A3)")
        assert sheet.get_dependencies("B1") == {"A1", "A2", "A3"}

    def test_reversed_range_normalization(self, sheet):
        sheet.set_cell("B1", "=SUM(B3:A1)")
        assert sheet.get_dependencies("B1") == {"A1", "A2", "A3", "B1", "B2", "B3"}

    def test_single_cell_range(self, sheet):
        sheet.set_cell("B1", "=SUM(A1:A1)")
        assert sheet.get_dependencies("B1") == {"A1"}

    def test_normalized_uppercase(self, sheet):
        sheet.set_cell("a1", "=b2+aa10")
        assert sheet.get_dependencies("a1") == {"B2", "AA10"}

    def test_literal_cell_has_no_dependencies(self, sheet):
        sheet.set_cell("A1", 5)
        assert sheet.get_dependencies("A1") == set()

    def test_unset_cell_has_no_dependencies(self, sheet):
        assert sheet.get_dependencies("Z9") == set()

    def test_nested_functions(self, sheet):
        sheet.set_cell("B1", "=SUM(A1:A2)*MAX(B1, C2)")
        assert sheet.get_dependencies("B1") == {"A1", "A2", "B1", "C2"}

    def test_both_branches_of_if_are_dependencies(self, sheet):
        sheet.set_cell("B1", "=IF(C1, A1, D1)")
        assert sheet.get_dependencies("B1") == {"A1", "C1", "D1"}

    def test_syntax_error_cell_has_no_dependencies(self, sheet):
        sheet.set_cell("B1", "=1 + * 2")
        assert sheet.get_dependencies("B1") == set()

    def test_invalid_ref_raises(self, sheet):
        with pytest.raises(ValueError):
            sheet.get_dependencies("1A")

    def test_returns_set_type(self, sheet):
        sheet.set_cell("A1", "=B1")
        assert isinstance(sheet.get_dependencies("A1"), set)


class TestDependents:
    def test_simple_chain(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("C1", "=B1+1")
        assert sheet.get_dependents("A1") == {"B1"}
        assert sheet.get_dependents("B1") == {"C1"}
        assert sheet.get_dependents("C1") == set()

    def test_diamond(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=A1*2")
        sheet.set_cell("C1", "=A1+3")
        sheet.set_cell("D1", "=B1+C1")
        assert sheet.get_dependents("A1") == {"B1", "C1"}
        assert sheet.get_dependents("B1") == {"D1"}
        assert sheet.get_dependents("C1") == {"D1"}
        assert sheet.get_dependents("D1") == set()

    def test_range_cells_are_dependents(self, sheet):
        sheet.set_cell("E5", "=SUM(A1:A3)")
        assert sheet.get_dependents("A1") == {"E5"}
        assert sheet.get_dependents("A2") == {"E5"}
        assert sheet.get_dependents("A3") == {"E5"}
        assert sheet.get_dependents("B1") == set()

    def test_unset_and_unknown_cells(self, sheet):
        assert sheet.get_dependents("A1") == set()
        assert sheet.get_dependents("ZZ99") == set()

    def test_invalid_ref_raises(self, sheet):
        with pytest.raises(ValueError):
            sheet.get_dependents("")


class TestGraphMaintenance:
    def test_edges_removed_when_formula_replaced_by_literal(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1+1")
        assert sheet.get_dependents("A1") == {"B1"}
        sheet.set_cell("B1", 99)
        assert sheet.get_dependents("A1") == set()
        assert sheet.get_dependencies("B1") == set()

    def test_edges_removed_on_clear(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1+1")
        sheet.clear_cell("B1")
        assert sheet.get_dependents("A1") == set()
        assert sheet.get_value("B1") is None

    def test_edges_rewired(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("C1", 10)
        sheet.set_cell("B1", "=A1")
        assert sheet.get_dependents("A1") == {"B1"}
        sheet.set_cell("B1", "=C1")
        assert sheet.get_dependents("A1") == set()
        assert sheet.get_dependents("C1") == {"B1"}
        assert sheet.get_dependencies("B1") == {"C1"}
        assert sheet.get_value("B1") == 10

    def test_cycle_edges_do_not_leak_after_break(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        assert sheet.get_value("A1") == CellError("#CYCLE!")
        sheet.set_cell("B1", 42)
        assert sheet.get_value("A1") == 42
        assert sheet.get_value("B1") == 42
        # A1 = "=B1": A1 depends on B1, so B1's dependents are {A1}
        assert sheet.get_dependents("B1") == {"A1"}
        assert sheet.get_dependents("A1") == set()
        # A1 still depends on B1 and keeps the right value
        sheet.set_cell("B1", 43)
        assert sheet.get_value("A1") == 43

    def test_overwriting_cell_with_new_formula_updates_graph(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", 2)
        sheet.set_cell("C1", "=A1")
        assert sheet.get_dependents("A1") == {"C1"}
        sheet.set_cell("C1", "=B1")
        assert sheet.get_dependents("A1") == set()
        assert sheet.get_dependents("B1") == {"C1"}
        assert sheet.get_value("C1") == 2
