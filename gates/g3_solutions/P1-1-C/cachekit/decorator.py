from __future__ import annotations

import functools
import threading
from typing import Any, Callable, Iterable, TypeVar

from .cache import Cache, _MISSING
from .utils import make_cache_key

F = TypeVar("F", bound=Callable[..., Any])


def cached(
    cache: Cache,
    ttl: float | None = None,
    tags: Iterable[str] | None = None,
    key_prefix: str | None = None,
    singleflight: bool = False,
) -> Callable[[F], F]:
    """Decorator that caches function return values in the given Cache."""
    inflight_lock = threading.Lock()
    inflight: dict[str, tuple[threading.Event, dict[str, Any]]] = {}

    def decorator(func: F) -> F:
        prefix = key_prefix or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = make_cache_key(prefix, args, kwargs)
            value = cache.get_or_missing(key)
            if value is not _MISSING:
                return value

            if not singleflight:
                result = func(*args, **kwargs)
                cache.set(key, result, ttl=ttl, tags=tags)
                return result

            is_leader = False
            with inflight_lock:
                if key in inflight:
                    event, box = inflight[key]
                else:
                    event = threading.Event()
                    box: dict[str, Any] = {"value": None, "error": None}
                    inflight[key] = (event, box)
                    is_leader = True

            if not is_leader:
                event.wait()
                if box["error"] is not None:
                    raise box["error"]
                return box["value"]

            try:
                result = func(*args, **kwargs)
                cache.set(key, result, ttl=ttl, tags=tags)
                box["value"] = result
                return result
            except BaseException as exc:
                box["error"] = exc
                raise
            finally:
                with inflight_lock:
                    inflight.pop(key, None)
                event.set()

        return wrapper  # type: ignore[return-value]

    return decorator
