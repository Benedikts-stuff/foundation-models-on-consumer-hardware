from __future__ import annotations

import json
import zlib
from abc import ABC, abstractmethod
from typing import Any


class Serializer(ABC):
    @abstractmethod
    def dumps(self, value: Any) -> bytes:
        ...

    @abstractmethod
    def loads(self, data: bytes) -> Any:
        ...


class IdentitySerializer(Serializer):
    """Pass-through serializer for in-memory backends."""

    def dumps(self, value: Any) -> Any:
        return value

    def loads(self, data: Any) -> Any:
        return data


class JsonSerializer(Serializer):
    """JSON serializer with optional zlib compression."""

    def __init__(self, compress: bool = False, level: int = 6) -> None:
        self._compress = compress
        self._level = level

    def dumps(self, value: Any) -> bytes:
        raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if self._compress:
            return zlib.compress(raw, level=self._level)
        return raw

    def loads(self, data: bytes) -> Any:
        if self._compress:
            data = zlib.decompress(data)
        return json.loads(data.decode("utf-8"))
