from __future__ import annotations

from collections import defaultdict
from typing import Iterable


class TagIndex:
    """Maintains a mapping from tags to cache keys for group invalidation."""

    def __init__(self) -> None:
        self._tag_to_keys: dict[str, set[str]] = defaultdict(set)

    def add(self, key: str, tags: Iterable[str]) -> None:
        for tag in tags:
            self._tag_to_keys[tag].add(key)

    def remove_key(self, key: str) -> None:
        empty_tags: list[str] = []
        for tag, keys in self._tag_to_keys.items():
            keys.discard(key)
            if not keys:
                empty_tags.append(tag)
        for tag in empty_tags:
            del self._tag_to_keys[tag]

    def pop_tag(self, tag: str) -> set[str]:
        return self._tag_to_keys.pop(tag, set())

    def keys_for_tag(self, tag: str) -> set[str]:
        return set(self._tag_to_keys.get(tag, ()))

    def clear(self) -> None:
        self._tag_to_keys.clear()
