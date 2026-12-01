"""Recursive-descent parser producing the formula AST.

Grammar (lowest to highest precedence):

    expr         := comparison
    comparison   := additive (('=' | '<>' | '!=' | '<' | '<=' | '>' | '>=') additive)?
    additive     := multiplicative (('+' | '-') multiplicative)*
    multiplicative := power (('*' | '/') power)*
    power        := unary ('^' power)?          # right-associative
    unary        := ('+' | '-') unary | primary
    primary      := NUMBER | STRING | TRUE | FALSE | NAME
                 | CELL_REF | '(' expr ')' | IDENT '(' args ')'
    args         := (arg (',' arg)*)?
    arg          := CELL_REF ':' CELL_REF | comparison
"""

from .ast import BinOp, Bool, Call, CellRef, Name, Num, Range, Str, UnaryOp
from .tokenizer import Token, TokenError, tokenize


class FormulaSyntaxError(ValueError):
    """Raised when a formula cannot be parsed."""


_COMP_OPS = {"EQ": "=", "NE": "<>", "LT": "<", "LE": "<=", "GT": ">", "GE": ">="}


class _Parser:
    def __init__(self, tokens: list[Token]):
        self._tokens = tokens
        self._pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def advance(self) -> Token:
        tok = self._tokens[self._pos]
        if tok.kind != "EOF":
            self._pos += 1
        return tok

    def expect(self, kind: str) -> Token:
        tok = self.advance()
        if tok.kind != kind:
            raise FormulaSyntaxError(f"expected {kind}, got {tok.value!r}")
        return tok

    def parse(self):
        if self.peek().kind == "EOF":
            raise FormulaSyntaxError("empty formula")
        node = self._comparison()
        tok = self.peek()
        if tok.kind != "EOF":
            raise FormulaSyntaxError(f"unexpected token {tok.value!r}")
        return node

    def _comparison(self):
        left = self._additive()
        tok = self.peek()
        if tok.kind in _COMP_OPS:
            self.advance()
            right = self._additive()
            return BinOp(_COMP_OPS[tok.kind], left, right)
        return left

    def _additive(self):
        left = self._multiplicative()
        while self.peek().kind in ("PLUS", "MINUS"):
            op = "+" if self.peek().kind == "PLUS" else "-"
            self.advance()
            right = self._multiplicative()
            left = BinOp(op, left, right)
        return left

    def _multiplicative(self):
        left = self._power()
        while self.peek().kind in ("STAR", "SLASH"):
            op = "*" if self.peek().kind == "STAR" else "/"
            self.advance()
            right = self._power()
            left = BinOp(op, left, right)
        return left

    def _power(self):
        base = self._unary()
        if self.peek().kind == "CARET":
            self.advance()
            exponent = self._power()
            return BinOp("^", base, exponent)
        return base

    def _unary(self):
        tok = self.peek()
        if tok.kind in ("PLUS", "MINUS"):
            self.advance()
            operand = self._unary()
            return UnaryOp("+" if tok.kind == "PLUS" else "-", operand)
        return self._primary()

    def _primary(self):
        tok = self.peek()
        kind = tok.kind
        if kind == "NUM":
            self.advance()
            return Num(tok.value)
        if kind == "STR":
            self.advance()
            return Str(tok.value)
        if kind == "CELL":
            self.advance()
            if self.peek().kind == "COLON":
                raise FormulaSyntaxError("ranges are only allowed as function arguments")
            return CellRef(tok.value)
        if kind == "LP":
            self.advance()
            node = self._comparison()
            self.expect("RP")
            return node
        if kind == "IDENT":
            name = tok.value.upper()
            self.advance()
            if name in ("TRUE", "FALSE"):
                return Bool(name == "TRUE")
            if self.peek().kind == "LP":
                self.advance()
                args = self._args()
                self.expect("RP")
                return Call(name, args)
            return Name(name)
        raise FormulaSyntaxError(f"unexpected token {tok.value!r}")

    def _args(self):
        args = []
        if self.peek().kind == "RP":
            return tuple(args)
        while True:
            p0, p1, p2 = self.peek(0), self.peek(1), self.peek(2)
            if p0.kind == "CELL" and p1.kind == "COLON" and p2.kind == "CELL":
                a = self.advance()
                self.advance()
                b = self.advance()
                args.append(Range(a.value, b.value))
            else:
                args.append(self._comparison())
            tok = self.peek()
            if tok.kind == "COMMA":
                self.advance()
                continue
            if tok.kind == "RP":
                return tuple(args)
            raise FormulaSyntaxError(f"expected ',' or ')', got {tok.value!r}")


def parse_formula(body: str):
    """Parse a formula body (without the leading ``=``) into an AST."""
    try:
        tokens = tokenize(body)
    except TokenError as exc:
        raise FormulaSyntaxError(str(exc)) from exc
    return _Parser(tokens).parse()
