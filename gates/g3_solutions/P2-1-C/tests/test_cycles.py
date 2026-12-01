from sheetengine import CellError


CYCLE = CellError("#CYCLE!")


class TestCycleDetection:
    def test_direct_self_cycle(self, sheet):
        sheet.set_cell("A1", "=A1+1")
        assert sheet.get_value("A1") == CYCLE

    def test_self_cycle_via_range(self, sheet):
        sheet.set_cell("A1", "=SUM(A1)")
        assert sheet.get_value("A1") == CYCLE

    def test_two_cell_cycle(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        assert sheet.get_value("A1") == CYCLE
        assert sheet.get_value("B1") == CYCLE

    def test_three_cell_cycle_spec_example(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=C1")
        sheet.set_cell("C1", "=A1")
        assert sheet.get_value("A1") == CYCLE
        assert sheet.get_value("B1") == CYCLE
        assert sheet.get_value("C1") == CYCLE

    def test_six_cell_cycle(self, sheet):
        chain = ["A1", "B1", "C1", "D1", "E1", "F1"]
        for i, ref in enumerate(chain):
            nxt = chain[(i + 1) % len(chain)]
            sheet.set_cell(ref, f"={nxt}")
        for ref in chain:
            assert sheet.get_value(ref) == CYCLE


class TestDownstreamOfCycle:
    def test_dependents_of_cycle_are_errors(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("C1", "=A1+1")
        sheet.set_cell("D1", "=C1*2")
        assert sheet.get_value("C1") == CYCLE
        assert sheet.get_value("D1") == CYCLE

    def test_mixed_cycle_and_normal(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("D1", 5)
        sheet.set_cell("C1", "=A1+D1")
        sheet.set_cell("E1", "=D1*2")
        assert sheet.get_value("C1") == CYCLE
        assert sheet.get_value("E1") == 10

    def test_downstream_error_recovery(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("C1", "=A1+1")
        assert sheet.get_value("C1") == CYCLE
        sheet.set_cell("A1", 3)
        assert sheet.get_value("B1") == 3
        assert sheet.get_value("C1") == 4


class TestCycleRecovery:
    def test_recovery_spec_example(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=C1")
        sheet.set_cell("C1", "=A1")
        assert sheet.get_value("A1") == CYCLE
        sheet.set_cell("C1", 10)
        assert sheet.get_value("C1") == 10
        assert sheet.get_value("B1") == 10
        assert sheet.get_value("A1") == 10

    def test_cycle_created_late(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1")
        assert sheet.get_value("B1") == 1
        sheet.set_cell("A1", "=B1")
        assert sheet.get_value("A1") == CYCLE
        assert sheet.get_value("B1") == CYCLE
        sheet.set_cell("A1", 5)
        assert sheet.get_value("A1") == 5
        assert sheet.get_value("B1") == 5

    def test_cycle_reformed_after_recovery(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("A1", 1)
        assert sheet.get_value("A1") == 1
        sheet.set_cell("B1", "=A1")  # still fine: B1 <- A1
        assert sheet.get_value("B1") == 1
        sheet.set_cell("A1", "=B1")  # now a 2-cycle
        assert sheet.get_value("A1") == CYCLE
        assert sheet.get_value("B1") == CYCLE
        sheet.set_cell("B1", 7)
        assert sheet.get_value("A1") == 7
        assert sheet.get_value("B1") == 7

    def test_cycle_broken_at_middle(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=C1")
        sheet.set_cell("C1", "=A1")
        assert sheet.get_value("A1") == CYCLE
        sheet.set_cell("B1", 7)
        assert sheet.get_value("B1") == 7
        assert sheet.get_value("C1") == 7
        assert sheet.get_value("A1") == 7

    def test_independent_cells_unaffected(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("C1", 42)
        sheet.set_cell("D1", "=C1*2")
        assert sheet.get_value("C1") == 42
        assert sheet.get_value("D1") == 84


class TestNoFalsePositives:
    def test_plain_chain_is_not_a_cycle(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", 5)
        sheet.set_cell("C1", "=A1")
        assert sheet.get_value("A1") == 5
        assert sheet.get_value("B1") == 5
        assert sheet.get_value("C1") == 5

    def test_shared_dependency_is_not_a_cycle(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("C1", "=A1")
        sheet.set_cell("D1", "=B1+C1")
        assert sheet.get_value("D1") == 10

    def test_if_does_not_create_cycle_for_unread_cell(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=IF(TRUE, 2, A1)")
        assert sheet.get_value("B1") == 2
        sheet.set_cell("A1", 10)
        assert sheet.get_value("B1") == 2


class TestCycleInteractions:
    def test_cycle_with_diamond(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("C1", "=A1*2")
        sheet.set_cell("D1", "=C1+A1")
        assert sheet.get_value("C1") == CYCLE
        assert sheet.get_value("D1") == CYCLE
        sheet.set_cell("B1", 4)
        assert sheet.get_value("A1") == 4
        assert sheet.get_value("C1") == 8
        assert sheet.get_value("D1") == 12

    def test_error_and_cycle_distinct(self, sheet):
        sheet.set_cell("A1", "=B1")
        sheet.set_cell("B1", "=A1")
        sheet.set_cell("C1", "=A1/0")
        assert sheet.get_value("C1") == CYCLE  # cycle wins, no #DIV/0!

    def test_large_graph_with_cycle_and_updates(self, sheet):
        for i in range(1, 51):
            sheet.set_cell(f"A{i}", i)
        sheet.set_cell("B1", "=A1+A2")
        sheet.set_cell("B2", "=A2+A3")
        sheet.set_cell("C1", "=B1+B2")
        sheet.set_cell("X1", "=X2")
        sheet.set_cell("X2", "=X1")
        assert sheet.get_value("C1") == 8
        assert sheet.get_value("X1") == CYCLE
        sheet.set_cell("A2", 100)
        assert sheet.get_value("B1") == 101
        assert sheet.get_value("B2") == 103
        assert sheet.get_value("C1") == 204
        assert sheet.get_value("X1") == CYCLE
