"""Recursive-descent parser producing sheetengine ASTs.

Grammar (lowest to highest precedence):

    formula      := comparison EOF
    comparison   := additive (comp_op additive)?
    additive     := multiplicative (("+" | "-") multiplicative)*
    multiplicative := power (("*" | "/") power)*
    power        := signed ("^" unary)?          # right-associative
    unary        := ("+" | "-") unary | power
    signed       := ("+" | "-") signed | primary
    primary      := NUMBER | STRING | TRUE | FALSE
                 | REF (":" REF)?
                 | IDENT "(" args ")"
                 | "(" formula ")"

Per the specification, unary ``+``/``-`` bind tighter than ``^``, so
``-2^2`` is parsed as ``(-2)^2 == 4`` while ``2^-3`` is ``2 ** (-3)``.
"""

from __future__ import annotations

from .ast_nodes import (
    BinaryNode,
    BoolNode,
    FuncNode,
    Node,
    NumberNode,
    RangeNode,
    RefNode,
    StringNode,
    UnaryNode,
)
from .errors import FormulaError, NAME, REF, SYNTAX
from .refs import _MAX_COLUMN, _MAX_ROW, _REF_RE, column_index, normalize_range
from .tokens import Token, TokenType
from .tokenizer import Tokenizer

_COMPARISON_TOKENS = {
    TokenType.EQ: "=",
    TokenType.NE: "<>",
    TokenType.LT: "<",
    TokenType.LE: "<=",
    TokenType.GT: ">",
    TokenType.GE: ">=",
}

_INFIX_OPS = {
    TokenType.PLUS: "+",
    TokenType.MINUS: "-",
    TokenType.STAR: "*",
    TokenType.SLASH: "/",
}

_UNARY_OPS = {
    TokenType.PLUS: "+",
    TokenType.MINUS: "-",
}

_KNOWN_FUNCTIONS = frozenset(
    {
        "SUM",
        "AVG",
        "AVERAGE",
        "MIN",
        "MAX",
        "COUNT",
        "IF",
        "ABS",
        "ROUND",
        "CONCAT",
    }
)


def parse_formula(source: str) -> Node:
    """Parse a full formula (with or without a leading ``=``) into an AST.

    Raises ``FormulaError`` with an appropriate error code for anything that
    is not a valid formula.
    """
    if not isinstance(source, str):
        raise FormulaError(SYNTAX, "formula must be a string")
    text = source[1:] if source.startswith("=") else source
    tokens = Tokenizer(text).tokenize()
    parser = _Parser(tokens)
    try:
        return parser.parse_formula()
    except RecursionError:
        # Deeply nested parentheses (e.g. 300 of them) exhaust the Python
        # recursion limit; report it as a syntax error instead of crashing.
        raise FormulaError(SYNTAX, "formula is too deeply nested") from None


class _Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.pos = 0

    # -- token helpers -------------------------------------------------
    def peek(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        token = self.tokens[self.pos]
        if token.type is not TokenType.EOF:
            self.pos += 1
        return token

    def at(self, *types: TokenType) -> bool:
        return self.peek().type in types

    def expect(self, token_type: TokenType, what: str) -> Token:
        if self.peek().type is not token_type:
            raise FormulaError(SYNTAX, f"expected {what}")
        return self.advance()

    def unexpected(self) -> None:
        token = self.peek()
        if token.type is TokenType.EOF:
            raise FormulaError(SYNTAX, "unexpected end of formula")
        raise FormulaError(SYNTAX, f"unexpected {token.type.name} {token.value!r}")

    # -- grammar -------------------------------------------------------
    def parse_formula(self) -> Node:
        node = self.parse_comparison()
        if self.peek().type is not TokenType.EOF:
            self.unexpected()
        return node

    def parse_comparison(self) -> Node:
        left = self.parse_additive()
        if self.peek().type in _COMPARISON_TOKENS:
            op = _COMPARISON_TOKENS[self.advance().type]
            right = self.parse_additive()
            left = BinaryNode(op, left, right)
        return left

    def _infix(self, level, ops: tuple[TokenType, ...]) -> Node:
        node = level()
        while self.peek().type in ops:
            op = _INFIX_OPS[self.advance().type]
            node = BinaryNode(op, node, level())
        return node

    def parse_additive(self) -> Node:
        return self._infix(self.parse_multiplicative, (TokenType.PLUS, TokenType.MINUS))

    def parse_multiplicative(self) -> Node:
        return self._infix(self.parse_power, (TokenType.STAR, TokenType.SLASH))

    def parse_power(self) -> Node:
        base = self.parse_signed()
        if self.at(TokenType.CARET):
            self.advance()
            exponent = self.parse_unary()
            return BinaryNode("^", base, exponent)
        return base

    def parse_unary(self) -> Node:
        if self.at(TokenType.PLUS, TokenType.MINUS):
            op = _UNARY_OPS[self.advance().type]
            return UnaryNode(op, self.parse_unary())
        return self.parse_power()

    def parse_signed(self) -> Node:
        if self.at(TokenType.PLUS, TokenType.MINUS):
            op = _UNARY_OPS[self.advance().type]
            return UnaryNode(op, self.parse_signed())
        return self.parse_primary()

    def parse_primary(self) -> Node:
        token = self.peek()
        if token.type is TokenType.NUMBER:
            self.advance()
            return NumberNode(token.value)
        if token.type is TokenType.STRING:
            self.advance()
            return StringNode(token.value)
        if token.type is TokenType.LPAREN:
            self.advance()
            node = self.parse_comparison()
            self.expect(TokenType.RPAREN, "')'")
            return node
        if token.type is TokenType.IDENT:
            name = token.value.upper()
            if name in ("TRUE", "FALSE"):
                self.advance()
                return BoolNode(name == "TRUE")
            if self.tokens[self.pos + 1].type is TokenType.LPAREN:
                return self.parse_function_call(name)
            return self.parse_cell_or_name(token)
        self.unexpected()
        raise AssertionError("unreachable")

    def parse_cell_or_name(self, token: Token) -> Node:
        text = token.value.upper()
        match = _REF_RE.match(text)
        if match:
            self.advance()
            col = column_index(match.group(1))
            row = int(match.group(2))
            if row < 1 or row > _MAX_ROW or col > _MAX_COLUMN:
                raise FormulaError(REF, f"invalid cell reference {token.value!r}")
            return self.parse_ref_or_range(RefNode(f"{match.group(1)}{row}"))
        # A bare word (e.g. "ABC" or "A1B") that is not TRUE/FALSE and not a
        # function call: unknown name.
        self.advance()
        raise FormulaError(NAME, f"unknown name {token.value!r}")

    def parse_ref_or_range(self, first: RefNode) -> Node:
        if self.at(TokenType.COLON):
            self.advance()
            end_token = self.peek()
            if end_token.type is not TokenType.IDENT:
                raise FormulaError(SYNTAX, "expected cell reference after ':'")
            text = end_token.value.upper()
            match = _REF_RE.match(text)
            if not match:
                raise FormulaError(REF, f"invalid cell reference {end_token.value!r}")
            col = column_index(match.group(1))
            row = int(match.group(2))
            if row < 1 or row > _MAX_ROW or col > _MAX_COLUMN:
                raise FormulaError(REF, f"invalid cell reference {end_token.value!r}")
            self.advance()
            min_col, min_row, max_col, max_row = normalize_range(first.ref, f"{match.group(1)}{row}")
            return RangeNode(min_col, min_row, max_col, max_row)
        return first

    def parse_function_call(self, name: str) -> Node:
        if name not in _KNOWN_FUNCTIONS:
            self.advance()  # consume the identifier
            raise FormulaError(NAME, f"unknown function {name!r}")
        self.advance()  # consume the identifier
        self.expect(TokenType.LPAREN, "'(' after function name")
        args: list[Node] = []
        if not self.at(TokenType.RPAREN):
            args.append(self.parse_comparison())
            while self.at(TokenType.COMMA):
                self.advance()
                args.append(self.parse_comparison())
        self.expect(TokenType.RPAREN, "')'")
        return FuncNode(name, args)
