"""Lexer: turns a formula body (the text after ``=``) into a token stream."""

from __future__ import annotations

from .errors import FormulaError, SYNTAX
from .tokens import Token, TokenType, _MULTI_CHAR_TOKENS, _SINGLE_CHAR_TOKENS

_DIGITS = "0123456789"  # ASCII only: str.isdigit() also accepts "²", which int() rejects


class Tokenizer:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def tokenize(self) -> list[Token]:
        tokens: list[Token] = []
        text = self.text
        n = len(text)
        pos = 0
        while pos < n:
            ch = text[pos]
            if ch in " \t\r\n":
                pos += 1
                continue
            if ch in _DIGITS:
                end = pos
                while end < n and text[end] in _DIGITS:
                    end += 1
                if end < n and text[end] == "." and end + 1 < n and text[end + 1] in _DIGITS:
                    end += 1
                    while end < n and text[end] in _DIGITS:
                        end += 1
                literal = text[pos:end]
                value: object = float(literal) if "." in literal else int(literal)
                tokens.append(Token(TokenType.NUMBER, value, pos))
                pos = end
                continue
            if ch == '"':
                end = pos + 1
                chars: list[str] = []
                closed = False
                while end < n:
                    c = text[end]
                    if c == '"':
                        if end + 1 < n and text[end + 1] == '"':
                            chars.append('"')
                            end += 2
                        else:
                            closed = True
                            end += 1
                            break
                    elif c == "\\":
                        if end + 1 >= n:
                            break
                        # Any backslash-escape yields the escaped character.
                        chars.append(text[end + 1])
                        end += 2
                    else:
                        chars.append(c)
                        end += 1
                if not closed:
                    raise FormulaError(SYNTAX, "unterminated string literal")
                tokens.append(Token(TokenType.STRING, "".join(chars), pos))
                pos = end
                continue
            if ch.isalpha():
                end = pos + 1
                while end < n and (text[end].isalnum()):
                    end += 1
                tokens.append(Token(TokenType.IDENT, text[pos:end], pos))
                pos = end
                continue
            two = text[pos : pos + 2]
            if two in _MULTI_CHAR_TOKENS:
                tokens.append(Token(_MULTI_CHAR_TOKENS[two], two, pos))
                pos += 2
                continue
            if ch in _SINGLE_CHAR_TOKENS:
                tokens.append(Token(_SINGLE_CHAR_TOKENS[ch], ch, pos))
                pos += 1
                continue
            raise FormulaError(SYNTAX, f"unexpected character {ch!r} at position {pos}")
        tokens.append(Token(TokenType.EOF, None, pos))
        return tokens
