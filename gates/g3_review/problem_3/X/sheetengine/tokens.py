"""Token types and token records for the sheetengine lexer."""

from __future__ import annotations

from enum import Enum
from dataclasses import dataclass


class TokenType(Enum):
    NUMBER = "NUMBER"
    STRING = "STRING"
    IDENT = "IDENT"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    COMMA = "COMMA"
    COLON = "COLON"
    PLUS = "PLUS"
    MINUS = "MINUS"
    STAR = "STAR"
    SLASH = "SLASH"
    CARET = "CARET"
    EQ = "EQ"
    NE = "NE"  # <> or !=
    LT = "LT"
    LE = "LE"
    GT = "GT"
    GE = "GE"
    EOF = "EOF"


_SINGLE_CHAR_TOKENS = {
    "(": TokenType.LPAREN,
    ")": TokenType.RPAREN,
    ",": TokenType.COMMA,
    ":": TokenType.COLON,
    "+": TokenType.PLUS,
    "-": TokenType.MINUS,
    "*": TokenType.STAR,
    "/": TokenType.SLASH,
    "^": TokenType.CARET,
    "=": TokenType.EQ,
    "<": TokenType.LT,
    ">": TokenType.GT,
}

_MULTI_CHAR_TOKENS = {
    "<>": TokenType.NE,
    "!=": TokenType.NE,
    "<=": TokenType.LE,
    ">=": TokenType.GE,
}

@dataclass(frozen=True)
class Token:
    type: TokenType
    value: object
    pos: int

    def __repr__(self) -> str:
        return f"Token({self.type.name}, {self.value!r}, pos={self.pos})"



