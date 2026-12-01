import threading
import time

from cachekit import Cache, cached


def test_cached_decorator_basic():
    cache = Cache()
    calls = 0

    @cached(cache)
    def compute(x: int, y: int = 10) -> int:
        nonlocal calls
        calls += 1
        return x + y

    assert compute(2, y=3) == 5
    assert compute(2, y=3) == 5
    assert calls == 1

    assert compute(2, y=4) == 6
    assert calls == 2


def test_cached_singleflight_deduplicates_concurrent_calls():
    cache = Cache()
    calls = 0
    started = threading.Event()
    release = threading.Event()

    @cached(cache, singleflight=True)
    def slow_fetch(item_id: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        release.wait(timeout=2.0)
        return f"val:{item_id}"

    results: list[str] = []

    def worker():
        results.append(slow_fetch("abc"))

    t1 = threading.Thread(target=worker)
    t1.start()
    assert started.wait(timeout=2.0)

    t2 = threading.Thread(target=worker)
    t3 = threading.Thread(target=worker)
    t2.start()
    t3.start()
    time.sleep(0.05)
    release.set()

    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    t3.join(timeout=2.0)

    assert calls == 1
    assert results == ["val:abc", "val:abc", "val:abc"]
