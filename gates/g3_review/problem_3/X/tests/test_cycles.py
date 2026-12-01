"""Circular references: detection, propagation, and recovery."""

from __future__ import annotations

from sheetengine import CellError, Spreadsheet


def fresh() -> Spreadsheet:
    return Spreadsheet()


class TestCycleDetection:
    def test_self_reference(self):
        s = fresh()
        s.set_cell("A1", "=A1 + 1")
        assert s.get_value("A1") == CellError("#CYCLE!")

    def test_self_reference_plain(self):
        s = fresh()
        s.set_cell("A1", "=A1")
        assert s.get_value("A1") == CellError("#CYCLE!")

    def test_two_cell_cycle(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        assert s.get_value("B1") == CellError("#CYCLE!")

    def test_two_cell_cycle_with_arithmetic(self):
        s = fresh()
        s.set_cell("A1", "=B1 + 1")
        s.set_cell("B1", "=A1 + 1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        assert s.get_value("B1") == CellError("#CYCLE!")

    def test_three_cell_cycle(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=C1")
        s.set_cell("C1", "=A1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        assert s.get_value("B1") == CellError("#CYCLE!")
        assert s.get_value("C1") == CellError("#CYCLE!")

    def test_cycle_through_range(self):
        s = fresh()
        s.set_cell("A1", 5)
        s.set_cell("A2", "=SUM(A1:A2)")  # range includes the formula cell
        assert s.get_value("A2") == CellError("#CYCLE!")

    def test_indirect_cycle_via_function(self):
        s = fresh()
        s.set_cell("A1", "=SUM(B1)")
        s.set_cell("B1", "=SUM(A1)")
        assert s.get_value("A1") == CellError("#CYCLE!")
        assert s.get_value("B1") == CellError("#CYCLE!")


class TestCycleDependents:
    def test_dependent_of_cycle_is_cycle(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        s.set_cell("C1", "=A1 + 1")
        assert s.get_value("C1") == CellError("#CYCLE!")

    def test_transitive_dependents_of_cycle(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        s.set_cell("C1", "=A1 + 1")
        s.set_cell("D1", "=C1 + 1")
        s.set_cell("E1", "=SUM(D1, A1)")
        assert s.get_value("C1") == CellError("#CYCLE!")
        assert s.get_value("D1") == CellError("#CYCLE!")
        assert s.get_value("E1") == CellError("#CYCLE!")

    def test_unrelated_cells_unaffected_by_cycle(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        s.set_cell("X1", 5)
        s.set_cell("X2", "=X1 * 2")
        assert s.get_value("X2") == 10

    def test_cycle_does_not_break_independent_graphs(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        s.set_cell("C1", 1)
        s.set_cell("D1", "=C1 + 1")
        s.set_cell("E1", "=D1 + 1")
        assert s.get_value("D1") == 2
        assert s.get_value("E1") == 3


class TestCycleRecovery:
    def test_break_cycle_by_literal(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        s.set_cell("B1", 10)
        assert s.get_value("B1") == 10
        assert s.get_value("A1") == 10

    def test_break_cycle_by_clear(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        s.clear_cell("A1")
        assert s.get_value("A1") is None
        # "=A1" of an empty cell is empty itself (arithmetic would coerce to 0)
        assert s.get_value("B1") is None
        s.set_cell("A1", 7)
        assert s.get_value("B1") == 7

    def test_break_cycle_in_three_cell_chain(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=C1")
        s.set_cell("C1", "=A1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        assert s.get_value("B1") == CellError("#CYCLE!")
        assert s.get_value("C1") == CellError("#CYCLE!")
        s.set_cell("C1", 10)
        assert s.get_value("C1") == 10
        assert s.get_value("B1") == 10
        assert s.get_value("A1") == 10

    def test_dependents_recover_with_correct_values(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        s.set_cell("C1", "=A1 + 1")
        s.set_cell("D1", "=C1 * 2")
        assert s.get_value("D1") == CellError("#CYCLE!")
        s.set_cell("B1", 4)
        assert s.get_value("B1") == 4
        assert s.get_value("A1") == 4
        assert s.get_value("C1") == 5
        assert s.get_value("D1") == 10

    def test_reform_and_break_again(self):
        s = fresh()
        s.set_cell("A1", "=B1 + 1")
        s.set_cell("B1", "=A1 + 1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        s.set_cell("B1", 1)
        assert s.get_value("A1") == 2
        assert s.get_value("B1") == 1
        # create a new cycle in the same cells
        s.set_cell("B1", "=A1 + 1")
        s.set_cell("A1", "=B1 + 1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        assert s.get_value("B1") == CellError("#CYCLE!")
        # and break it again
        s.set_cell("A1", 0)
        assert s.get_value("A1") == 0
        assert s.get_value("B1") == 1

    def test_cycle_broken_by_dependency_change(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=A1")
        assert s.get_value("A1") == CellError("#CYCLE!")
        # A1 no longer depends on B1
        s.set_cell("A1", "=1")
        assert s.get_value("A1") == 1
        assert s.get_value("B1") == 1

    def test_cycle_involving_if_short_circuit(self):
        s = fresh()
        s.set_cell("A1", "=B1")
        s.set_cell("B1", "=IF(C1, 1, A1)")
        s.set_cell("C1", True)
        # The cycle edge B1 -> A1 exists but the taken branch skips it.
        assert s.get_value("B1") == 1
        assert s.get_value("A1") == 1
        s.set_cell("C1", False)
        # Now the taken branch goes through A1: a real cycle.
        assert s.get_value("A1") == CellError("#CYCLE!")
        assert s.get_value("B1") == CellError("#CYCLE!")

    def test_long_chain_with_cycle_at_end(self):
        s = fresh()
        for i in range(1, 50):
            s.set_cell(f"A{i}", f"=A{i + 1} + 1")
        s.set_cell("A50", "=A49")
        assert s.get_value("A25") == CellError("#CYCLE!")
        s.set_cell("A50", 100)
        assert s.get_value("A50") == 100
        assert s.get_value("A49") == 101
        assert s.get_value("A1") == 149


class TestDiamondAndReactivity:
    def test_spec_diamond_single_update(self):
        s = fresh()
        s.set_cell("A1", 5)
        s.set_cell("B1", "=A1 * 2")
        s.set_cell("C1", "=A1 + 3")
        s.set_cell("D1", "=B1 + C1")
        assert s.get_value("D1") == 5 * 2 + 5 + 3
        s.set_cell("A1", 10)
        assert s.get_value("B1") == 20
        assert s.get_value("C1") == 13
        assert s.get_value("D1") == 33

    def test_deep_diamond(self):
        s = fresh()
        s.set_cell("A1", 2)
        s.set_cell("B1", "=A1 + A1")
        s.set_cell("C1", "=A1 * 3")
        s.set_cell("D1", "=B1 + C1")
        s.set_cell("E1", "=D1 * D1")
        assert s.get_value("E1") == (4 + 6) ** 2
        s.set_cell("A1", 3)
        assert s.get_value("B1") == 6
        assert s.get_value("C1") == 9
        assert s.get_value("D1") == 15
        assert s.get_value("E1") == 225

    def test_formula_set_before_its_dependencies(self):
        s = fresh()
        s.set_cell("B1", "=A1 + 1")  # A1 still empty
        assert s.get_value("B1") == 1
        s.set_cell("A1", 9)
        assert s.get_value("B1") == 10

    def test_chained_updates(self):
        s = fresh()
        s.set_cell("A1", 1)
        s.set_cell("B1", "=A1 + 1")
        s.set_cell("C1", "=B1 + 1")
        for expected_b, expected_c in ((2, 3), (3, 4), (4, 5)):
            s.set_cell("A1", expected_b - 1)
            assert s.get_value("B1") == expected_b
            assert s.get_value("C1") == expected_c

    def test_update_in_middle_of_chain(self):
        s = fresh()
        s.set_cell("A1", 1)
        s.set_cell("B1", "=A1 + 1")
        s.set_cell("C1", "=B1 + 1")
        s.set_cell("B1", 100)  # B1 becomes a literal
        assert s.get_value("B1") == 100
        assert s.get_value("C1") == 101
        s.set_cell("B1", "=A1 * 10")
        assert s.get_value("B1") == 10
        assert s.get_value("C1") == 11

    def test_clear_middle_of_chain(self):
        s = fresh()
        s.set_cell("A1", 1)
        s.set_cell("B1", "=A1 + 1")
        s.set_cell("C1", "=B1 + 1")
        assert s.get_value("C1") == 3
        s.clear_cell("B1")
        assert s.get_value("C1") == 1

    def test_error_recovery_through_diamond(self):
        s = fresh()
        s.set_cell("A1", 5)
        s.set_cell("B1", "=A1 / A1")  # fine: 1.0
        s.set_cell("C1", "=B1 + 1")
        assert s.get_value("C1") == 2
        s.set_cell("A1", 0)
        assert s.get_value("B1") == CellError("#DIV/0!")
        assert s.get_value("C1") == CellError("#DIV/0!")
        s.set_cell("A1", 2)
        assert s.get_value("B1") == 1.0
        assert s.get_value("C1") == 2.0

    def test_large_graph_consistency(self):
        s = fresh()
        s.set_cell("A1", 1)
        for i in range(2, 101):
            s.set_cell(f"A{i}", f"=A{i - 1} + 1")
        assert s.get_value("A100") == 100
        s.set_cell("A1", 10)
        assert s.get_value("A100") == 109
        s.set_cell("A50", 1000)  # break the chain at the middle
        assert s.get_value("A50") == 1000
        assert s.get_value("A100") == 1050
        assert s.get_value("A49") == 58


class TestDeepGraphs:
    """Very long dependency chains and large cycles must not recurse away."""

    def test_long_chain_propagates(self):
        s = fresh()
        n = 2000
        for i in range(1, n):
            s.set_cell(f"A{i}", f"=A{i + 1}")
        s.set_cell(f"A{n}", 5)
        assert s.get_value("A1") == 5
        s.set_cell(f"A{n}", 7)
        assert s.get_value("A1") == 7

    def test_large_cycle_reports_cycle_and_recovers(self):
        s = fresh()
        n = 500
        for i in range(1, n):
            s.set_cell(f"A{i}", f"=A{i + 1}")
        s.set_cell(f"A{n}", "=A1")
        for ref in ("A1", f"A{n // 2}", f"A{n}"):
            assert s.get_value(ref) == CellError("#CYCLE!")
        s.set_cell("A1", 3)
        assert s.get_value("A1") == 3
        assert s.get_value(f"A{n - 1}") == 3

    def test_unchanged_deep_closure_is_not_rerecursed(self):
        s = fresh()
        n = 2000
        for i in range(2, n):
            s.set_cell(f"A{i}", f"=A{i + 1}")
        s.set_cell(f"A{n}", 5)
        s.set_cell("Z1", "=A2 + W1")
        s.set_cell("W1", 1)
        assert s.get_value("Z1") == 6
        # Only W1 and Z1 are affected; the 2000-deep A-chain must be read
        # from its cached values, not re-evaluated recursively.
        s.set_cell("W1", 10)
        assert s.get_value("Z1") == 15
        assert s.get_value(f"A{n}") == 5

    def test_cycle_with_nested_formulas_stays_shallow(self):
        # A cycle where every cell's formula is a deeply nested expression:
        # the recursion bound must account for total AST size, not just the
        # number of affected cells.
        s = fresh()
        n, depth = 100, 60
        for i in range(1, n + 1):
            formula = f"A{i % n + 1}"
            for _ in range(depth):
                formula = f"1+({formula})"
            s.set_cell(f"A{i}", f"={formula}")
        for ref in ("A1", f"A{n // 2}", f"A{n}"):
            assert s.get_value(ref) == CellError("#CYCLE!")
        s.set_cell("A1", 3)
        assert s.get_value("A1") == 3
        assert s.get_value(f"A{n}") == depth + 3
