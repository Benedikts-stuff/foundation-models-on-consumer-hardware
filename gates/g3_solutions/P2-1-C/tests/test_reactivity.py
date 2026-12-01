from sheetengine import CellError


class TestDiamond:
    def test_spec_example(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=A1*2")
        sheet.set_cell("C1", "=A1+3")
        sheet.set_cell("D1", "=B1+C1")
        assert sheet.get_value("B1") == 10
        assert sheet.get_value("C1") == 8
        assert sheet.get_value("D1") == 18
        # single update pass keeps the whole diamond consistent
        sheet.set_cell("A1", 10)
        assert sheet.get_value("B1") == 20
        assert sheet.get_value("C1") == 13
        assert sheet.get_value("D1") == 33

    def test_repeated_updates(self, sheet):
        sheet.set_cell("A1", 0)
        sheet.set_cell("B1", "=A1*2")
        sheet.set_cell("C1", "=A1+3")
        sheet.set_cell("D1", "=B1+C1")
        for value in range(1, 11):
            sheet.set_cell("A1", value)
            assert sheet.get_value("B1") == value * 2
            assert sheet.get_value("C1") == value + 3
            assert sheet.get_value("D1") == value * 2 + value + 3


class TestPropagation:
    def test_update_propagates_through_chain(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1+1")
        sheet.set_cell("C1", "=B1*2")
        sheet.set_cell("D1", "=C1-3")
        assert sheet.get_value("D1") == 1
        sheet.set_cell("A1", 10)
        assert sheet.get_value("B1") == 11
        assert sheet.get_value("C1") == 22
        assert sheet.get_value("D1") == 19

    def test_long_chain(self, sheet):
        sheet.set_cell("A1", 0)
        for i in range(2, 26):
            sheet.set_cell(f"A{i}", f"=A{i-1}+1")
        assert sheet.get_value("A25") == 24
        sheet.set_cell("A1", 100)
        assert sheet.get_value("A25") == 124

    def test_clear_root(self, sheet):
        sheet.set_cell("A1", 5)
        sheet.set_cell("B1", "=A1*2")
        sheet.set_cell("C1", "=B1+1")
        sheet.clear_cell("A1")
        assert sheet.get_value("A1") is None
        assert sheet.get_value("B1") == 0  # empty reads as 0
        assert sheet.get_value("C1") == 1

    def test_clear_middle(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1+1")
        sheet.set_cell("C1", "=B1+1")
        sheet.clear_cell("B1")
        assert sheet.get_value("B1") is None
        assert sheet.get_value("C1") == 1  # empty B1 -> 0 + 1


class TestForwardReferences:
    def test_formula_before_its_dependency(self, sheet):
        sheet.set_cell("B1", "=A1*2")
        assert sheet.get_value("B1") == 0  # A1 empty -> 0
        sheet.set_cell("A1", 5)
        assert sheet.get_value("B1") == 10

    def test_forward_reference_in_cycle_later(self, sheet):
        sheet.set_cell("B1", "=A1")
        assert sheet.get_value("B1") is None
        sheet.set_cell("A1", "=B1")
        assert sheet.get_value("A1") == CellError("#CYCLE!")
        assert sheet.get_value("B1") == CellError("#CYCLE!")
        sheet.set_cell("A1", 9)
        assert sheet.get_value("A1") == 9
        assert sheet.get_value("B1") == 9


class TestOverwrites:
    def test_set_same_formula_twice_is_idempotent(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1+1")
        sheet.set_cell("B1", "=A1+1")
        assert sheet.get_value("B1") == 2
        assert sheet.get_dependencies("B1") == {"A1"}

    def test_formula_to_literal_to_formula(self, sheet):
        sheet.set_cell("A1", 1)
        sheet.set_cell("B1", "=A1+1")
        assert sheet.get_value("B1") == 2
        sheet.set_cell("B1", 99)
        assert sheet.get_value("B1") == 99
        sheet.set_cell("B1", "=A1*10")
        assert sheet.get_value("B1") == 10

    def test_many_updates_stable(self, sheet):
        sheet.set_cell("B1", "=A1*3+1")
        for value in range(10):
            sheet.set_cell("A1", value)
            assert sheet.get_value("B1") == value * 3 + 1

    def test_value_none_when_referencing_empty(self, sheet):
        sheet.set_cell("B1", "=A1")
        assert sheet.get_value("B1") is None
        sheet.set_cell("A1", "hi")
        assert sheet.get_value("B1") == "hi"


class TestBoolRoundTrip:
    def test_bool_through_formula(self, sheet):
        sheet.set_cell("A1", True)
        sheet.set_cell("B1", "=A1")
        assert sheet.get_value("B1") is True
        sheet.set_cell("C1", "=A1=TRUE")
        assert sheet.get_value("C1") is True
        sheet.set_cell("A1", False)
        assert sheet.get_value("B1") is False
        assert sheet.get_value("C1") is False


class TestStress:
    def test_wide_grid(self, sheet):
        for i in range(1, 21):
            for j in range(1, 21):
                col = chr(ord("A") + j - 1)
                sheet.set_cell(f"{col}{i}", i * j)
        sheet.set_cell("Z1", "=SUM(A1:T1)+SUM(A2:T2)")
        row_sum = sum(range(1, 21))  # 210
        # row 1 sums to 210, row 2 to 2*210
        assert sheet.get_value("Z1") == row_sum * 3

    def test_deep_update_cascade(self, sheet):
        sheet.set_cell("A1", 1)
        prev = "A1"
        for i in range(2, 61):
            sheet.set_cell(f"A{i}", f"={prev}+1")
            prev = f"A{i}"
        assert sheet.get_value("A60") == 60
        sheet.set_cell("A1", 10)
        assert sheet.get_value("A60") == 69
