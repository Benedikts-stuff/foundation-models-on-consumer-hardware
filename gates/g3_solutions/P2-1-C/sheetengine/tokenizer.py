"""Lexer for the formula language."""

from dataclasses import dataclass


class TokenError(ValueError):
    """Raised when the input cannot be tokenized."""

    def __init__(self, message: str, pos: int):
        super().__init__(f"{message} at position {pos}")
        self.pos = pos


@dataclass(frozen=True)
class Token:
    kind: str
    value: object
    pos: int


_DIGITS = set("0123456789")
_TWO_CHAR_OPS = {"<>": "NE", "!=": "NE", "<=": "LE", ">=": "GE"}
_SINGLE_OPS = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "^": "CARET",
    "=": "EQ",
    "<": "LT",
    ">": "GT",
    "(": "LP",
    ")": "RP",
    ",": "COMMA",
    ":": "COLON",
}


def tokenize(text: str) -> list[Token]:
    """Tokenize a formula body (without the leading ``=``) into a list ending with EOF."""
    tokens: list[Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch in _DIGITS:
            j = i
            while j < n and text[j] in _DIGITS:
                j += 1
            if j + 1 < n and text[j] == "." and text[j + 1] in _DIGITS:
                j += 1
                while j < n and text[j] in _DIGITS:
                    j += 1
                tokens.append(Token("NUM", float(text[i:j]), i))
            else:
                try:
                    value = int(text[i:j])
                except ValueError:
                    raise TokenError("number literal too large", i) from None
                tokens.append(Token("NUM", value, i))
            i = j
            continue
        if ch == '"':
            start = i
            i += 1
            buf: list[str] = []
            while True:
                if i >= n:
                    raise TokenError("unterminated string literal", start)
                c = text[i]
                if c == "\\":
                    if i + 1 < n and text[i + 1] == '"':
                        buf.append('"')
                        i += 2
                    else:
                        raise TokenError("invalid escape in string literal", i)
                elif c == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        buf.append('"')
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    buf.append(c)
                    i += 1
            tokens.append(Token("STR", "".join(buf), start))
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (text[j].isalpha() or text[j] == "_"):
                j += 1
            letters = text[i:j]
            k = j
            while k < n and text[k] in _DIGITS:
                k += 1
            if k > j and letters.isascii() and letters.isalpha():
                try:
                    row = int(text[j:k])
                except ValueError:
                    raise TokenError(f"invalid cell reference '{text[i:k]}'", i) from None
                if row < 1:
                    raise TokenError(f"invalid cell reference '{text[i:k]}'", i)
                tokens.append(Token("CELL", letters.upper() + str(row), i))
            else:
                tokens.append(Token("IDENT", letters, i))
            i = k
            continue
        two = text[i:i + 2]
        if two in _TWO_CHAR_OPS:
            tokens.append(Token(_TWO_CHAR_OPS[two], two, i))
            i += 2
            continue
        if ch in _SINGLE_OPS:
            tokens.append(Token(_SINGLE_OPS[ch], ch, i))
            i += 1
            continue
        raise TokenError(f"unexpected character {ch!r}", i)
    tokens.append(Token("EOF", None, n))
    return tokens
