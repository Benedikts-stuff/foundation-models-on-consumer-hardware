"""Cell reference normalization, ranges, dependency and dependent queries."""

from __future__ import annotations


class TestDependencyQueries:
    def test_literal_cell_has_no_dependencies(self, sheet):
        sheet.set_cell("A1", 5)
        assert sheet.get_dependencies("A1") == set()

    def test_unset_cell_has_no_dependencies(self, sheet):
        assert sheet.get_dependencies("A1") == set()
        assert sheet.get_dependents("A1") == set()

    def test_simple_formula_dependencies(self, sheet):
        sheet.set_cell("A1", "=b2 + c3")
        assert sheet.get_dependencies("A1") == {"B2", "C3"}

    def test_dependencies_are_normalized_uppercase(self, sheet):
        sheet.set_cell("A1", "=aa10 + b2")
        assert sheet.get_dependencies("a1") == {"AA10", "B2"}

    def test_range_expansion(self, sheet):
        sheet.set_cell("A1", "=SUM(B1:B3)")
        assert sheet.get_dependencies("A1") == {"B1", "B2", "B3"}

    def test_2d_range_expansion_row_major(self, sheet):
        sheet.set_cell("Z1", "=SUM(A1:B2)")
        assert sheet.get_dependencies("Z1") == {"A1", "A2", "B1", "B2"}

    def test_reversed_range_covers_same_rectangle(self, sheet):
        sheet.set_cell("A1", "=SUM(B2:A1)")
        assert sheet.get_dependencies("A1") == {"A1", "A2", "B1", "B2"}

    def test_multi_letter_columns(self, sheet):
        sheet.set_cell("AA10", "=AB11")
        assert sheet.get_dependencies("AA10") == {"AB11"}

    def test_dependencies_of_nested_functions(self, sheet):
        sheet.set_cell("A1", "=IF(SUM(B1:B2) > MAX(C1, C2), ABS(D1), 0)")
        assert sheet.get_dependencies("A1") == {"B1", "B2", "C1", "C2", "D1"}

    def test_range_inside_function(self, sheet):
        sheet.set_cell("A1", "=CONCAT(B1:B2, C1)")
        assert sheet.get_dependencies("A1") == {"B1", "B2", "C1"}

    def test_dependents_basic(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1 + 1")
        sheet.set_cell("C1", "=A1 * 2")
        assert sheet.get_dependents("A1") == {"B1", "C1"}
        assert sheet.get_dependents("b1") == set()

    def test_dependents_of_cell_referenced_by_range(self, sheet):
        sheet.set_cell("A1", "=SUM(B1:B3)")
        assert sheet.get_dependents("B2") == {"A1"}
        assert sheet.get_dependents("B1") == {"A1"}
        assert sheet.get_dependents("B3") == {"A1"}
        assert sheet.get_dependents("B4") == set()

    def test_dependents_not_transitive(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1 + 1")
        sheet.set_cell("C1", "=B1 + 1")
        # C1 depends on B1, not directly on A1
        assert sheet.get_dependents("A1") == {"B1"}
        assert sheet.get_dependents("B1") == {"C1"}

    def test_edges_update_when_formula_changes(self, sheet):
        sheet.set_cell("A1", "=B1 + C1")
        assert sheet.get_dependencies("A1") == {"B1", "C1"}
        sheet.set_cell("A1", "=C1")
        assert sheet.get_dependencies("A1") == {"C1"}
        assert sheet.get_dependents("B1") == set()
        assert sheet.get_dependents("C1") == {"A1"}

    def test_edges_removed_when_formula_becomes_literal(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("A1", 9)
        assert sheet.get_dependencies("A1") == set()
        assert sheet.get_dependents("B1") == set()


class TestRangeSemantics:
    def test_reversed_range_sum(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", 2)
        sheet.set_cell("A2", 4)
        sheet.set_cell("B2", 8)
        sheet.set_cell("Z1", "=SUM(A1:B2)")
        sheet.set_cell("Z2", "=SUM(B2:A1)")
        assert sheet.get_value("Z1") == 15
        assert sheet.get_value("Z2") == 15

    def test_range_cells_update_reactivity(self, sheet):
        sheet.set_cell("A1", "=SUM(B1:B3)")
        sheet.set_cell("B2", 5)
        assert sheet.get_value("A1") == 5
        sheet.set_cell("B2", 10)
        assert sheet.get_value("A1") == 10
        sheet.set_cell("B9", 100)  # outside range: no effect
        assert sheet.get_value("A1") == 10

    def test_single_cell_range(self, sheet):
        sheet.set_cell("A1", 4)
        sheet.set_cell("B1", "=SUM(A1:A1)")
        assert sheet.get_value("B1") == 4
        assert sheet.get_dependencies("B1") == {"A1"}

    def test_range_with_error_cell_propagates(self, sheet):
        sheet.set_cell("A1", "=SUM(B1:B2)")
        sheet.set_cell("B1", 1)
        sheet.set_cell("B2", "=1/0")
        assert sheet.get_value("A1") == "#DIV/0!"
