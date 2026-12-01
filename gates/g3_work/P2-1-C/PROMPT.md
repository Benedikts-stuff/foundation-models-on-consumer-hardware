# Build from Scratch: Reactive Spreadsheet Formula Engine (`sheetengine`)

## Objective

Design and implement a reactive spreadsheet formula engine as a Python package named `sheetengine` (using only the Python standard library) inside this directory, along with a comprehensive `pytest` test suite in `tests/`.

**Constraint:** Do **not** use `eval()` or `exec()` to evaluate formulas. Implement a proper lexer/tokenizer, parser (AST or recursive descent), evaluator, and dependency graph.

---

## Required Public API

Export `Spreadsheet` and `CellError` from `sheetengine` (`from sheetengine import Spreadsheet, CellError`).

### `CellError`
- Represents an evaluation error stored as a cell's value.
- Must have a `.code: str` attribute (e.g. `"#DIV/0!"`, `"#CYCLE!"`, `"#REF!"`, `"#NAME?"`, `"#VALUE!"`, `"#SYNTAX!"`).
- `str(err)` must return `err.code`.
- Two `CellError` instances with the same `code` should compare equal (`CellError("#DIV/0!") == CellError("#DIV/0!")`).

### `Spreadsheet`
- `set_cell(ref: str, raw: int | float | bool | str | None) -> None`
  - Sets the raw value or formula for a cell reference (case-insensitive, e.g. `"a1"` and `"A1"` refer to the same cell; supports multi-letter columns like `"AA10"`).
  - Raise `ValueError` for invalid cell references (e.g. `"1A"`, `"A0"`, `""`, `"A-1"`).
  - If `raw` is `None`, clears the cell (same as `clear_cell(ref)`).
  - If `raw` is a `str` starting with `"="`, parse and evaluate it as a formula.
  - Otherwise store the literal value (`int`, `float`, `bool`, or plain `str`).
  - Automatically recalculates all affected dependent cells.
- `clear_cell(ref: str) -> None`
  - Removes the cell's formula/value and recalculates affected dependents.
- `get_value(ref: str) -> int | float | bool | str | None | CellError`
  - Returns the current evaluated value of the cell (`None` if unset/empty).
- `get_formula(ref: str) -> int | float | bool | str | None`
  - Returns the raw input stored in the cell (`None` if unset/empty).
- `get_dependencies(ref: str) -> set[str]`
  - Returns the set of normalized uppercase cell references (e.g. `{"A1", "B2"}`) that `ref` directly depends on (expanding ranges like `A1:A3` into `{"A1", "A2", "A3"}`).
- `get_dependents(ref: str) -> set[str]`
  - Returns the set of normalized uppercase cell references that directly depend on `ref`.

---

## Formula Language Specification

### Literals & Identifiers
- Numbers: integers (`42`) and decimals (`3.14`)
- Strings: double-quoted strings (`"hello"`, supporting escaped quotes `\"` or `""`)
- Booleans: `TRUE`, `FALSE` (case-insensitive)
- Cell references: `A1`, `b2`, `AA10` (case-insensitive; normalized to uppercase)
- Cell ranges: `A1:B3` (rectangular inclusive range; normalized so `B3:A1` also works or covers the same rectangle)

### Operators & Precedence (highest to lowest)
1. Parentheses: `( ... )`
2. Unary `+`, `-` (e.g., `-A1`, `-(2 + 3)`)
3. Exponentiation: `^` (**right-associative**, e.g. `2^3^2 == 512`)
4. Multiplication & Division: `*`, `/` (left-associative; division by zero yields `CellError("#DIV/0!")`)
5. Addition & Subtraction: `+`, `-` (left-associative)
6. Comparisons: `=`, `<>` (and `!=`), `<`, `<=`, `>`, `>=` (return `bool`)

### Built-in Functions (case-insensitive)
- `SUM(...)` — sum of numeric values across arguments and ranges (ignores empty cells and strings inside ranges)
- `AVG(...)` / `AVERAGE(...)` — arithmetic mean of numeric values (`CellError("#DIV/0!")` if no numeric values)
- `MIN(...)` / `MAX(...)` — minimum / maximum numeric value (0 if empty, or `CellError("#VALUE!")` on invalid direct args)
- `COUNT(...)` — count of numeric values (excluding booleans, strings, empty cells) across arguments and ranges
- `IF(condition, true_expr, false_expr)` — **must short-circuit**: only evaluate the chosen branch so `=IF(A1=0, 0, 10/A1)` does NOT return `#DIV/0!` when `A1` is `0`!
- `ABS(x)` — absolute value
- `ROUND(x, digits)` — round `x` to `digits` decimal places (`digits` optional, defaults to `0`)
- `CONCAT(...)` — concatenates arguments (and range cells in row-major order) as strings (empty cells treated as `""`)

### Semantics & Edge Cases
- **Empty cells**: reading an empty cell directly via `get_value` returns `None`. Inside numeric arithmetic (`=A1 + 5`), an empty cell behaves as `0`. Inside `CONCAT`, it behaves as `""`.
- **Error propagation**: if a formula references a cell containing a `CellError`, the error propagates (unless short-circuited by `IF`).
- **Unknown function**: returns `CellError("#NAME?")`.
- **Syntax error**: invalid formula syntax (e.g. `=1 + * 2`, `=(1 + 2`) does not crash `set_cell`; the cell evaluates to `CellError("#SYNTAX!")`.
- **Type mismatch**: e.g. `="abc" + 5` yields `CellError("#VALUE!")`.
- **Circular references**:
  - Direct (`A1 = "=A1 + 1"`) or indirect (`A1 = "=B1"`, `B1 = "=C1"`, `C1 = "=A1"`) cycles must **not** crash or infinite-loop.
  - Cells involved in a cycle (and cells depending on a cycle) must evaluate to `CellError("#CYCLE!")`.
  - When a cycle is later broken (e.g. `C1` is changed to `10`), all previously cyclic cells must automatically recover and evaluate to their correct values!
- **Diamond dependencies**: updating `A1` when `B1 = "=A1*2"`, `C1 = "=A1+3"`, `D1 = "=B1+C1"` must leave `D1` consistent in a single update pass.

---

## Requirements

1. Clean, modular package structure under `sheetengine/` (e.g., tokenizer, parser/AST, evaluator, graph/engine, types).
2. Zero third-party runtime dependencies (Python stdlib only).
3. Comprehensive `pytest` test suite in `tests/`.
4. All tests pass via `pytest`.
