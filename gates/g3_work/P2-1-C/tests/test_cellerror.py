from sheetengine import CellError


def test_code_attribute():
    err = CellError("#DIV/0!")
    assert err.code == "#DIV/0!"


def test_str_returns_code():
    for code in ("#DIV/0!", "#CYCLE!", "#REF!", "#NAME?", "#VALUE!", "#SYNTAX!"):
        assert str(CellError(code)) == code


def test_equality_by_code():
    assert CellError("#DIV/0!") == CellError("#DIV/0!")
    assert CellError("#VALUE!") == CellError("#VALUE!")
    assert not (CellError("#DIV/0!") == CellError("#VALUE!"))


def test_not_equal_to_non_errors():
    assert CellError("#VALUE!") != "#VALUE!"
    assert CellError("#VALUE!") != "anything"


def test_hash_consistent_with_equality():
    assert hash(CellError("#DIV/0!")) == hash(CellError("#DIV/0!"))
    assert len({CellError("#DIV/0!"), CellError("#DIV/0!")}) == 1


def test_all_documented_codes_constructible():
    for code in ("#DIV/0!", "#CYCLE!", "#REF!", "#NAME?", "#VALUE!", "#SYNTAX!"):
        assert CellError(code).code == code
