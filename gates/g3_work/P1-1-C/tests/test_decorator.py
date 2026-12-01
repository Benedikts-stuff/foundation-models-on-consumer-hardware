import threading
import time

import pytest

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


def test_cached_distinct_argument_types_do_not_collide():
    cache = Cache()
    calls: list = []

    @cached(cache)
    def fetch(x):
        calls.append(x)
        return f"{type(x).__name__}:{x}"

    r_int = fetch(1)
    r_str = fetch("1")
    r_bool = fetch(True)
    r_str_true = fetch("True")

    assert r_int == "int:1"
    assert r_str == "str:1"
    assert r_bool == "bool:True"
    assert r_str_true == "str:True"
    assert len({r_int, r_str, r_bool, r_str_true}) == 4
    assert calls == [1, "1", True, "True"]

    # repeated identical calls still hit the cache
    assert fetch(1) == r_int
    assert fetch("1") == r_str
    assert len(calls) == 4


def test_cached_argument_count_and_pipe_characters_do_not_collide():
    cache = Cache()
    calls: list = []

    @cached(cache)
    def g(a, b="x"):
        calls.append((a, b))
        return f"{a}+{b}"

    assert g("a|b") == "a|b+x"
    assert g("a", "b") == "a+b"
    assert calls == [("a|b", "x"), ("a", "b")]


def test_cached_kwargs_order_does_not_matter():
    cache = Cache()
    calls = 0

    @cached(cache)
    def f(x, y):
        nonlocal calls
        calls += 1
        return x - y

    assert f(x=1, y=2) == -1
    assert f(y=2, x=1) == -1
    assert calls == 1


def test_cached_singleflight_follower_sees_exception():
    cache = Cache()
    started = threading.Event()
    release = threading.Event()
    calls = 0

    class BoomError(RuntimeError):
        pass

    @cached(cache, singleflight=True)
    def boom(x: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        release.wait(timeout=2.0)
        raise BoomError("kaboom")

    errors: list[BaseException] = []
    values: list = []

    def worker():
        try:
            values.append(boom("k"))
        except BoomError as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t1.start()
    assert started.wait(timeout=2.0)

    t2 = threading.Thread(target=worker)
    t3 = threading.Thread(target=worker)
    t2.start()
    t3.start()
    time.sleep(0.05)
    release.set()

    for t in (t1, t2, t3):
        t.join(timeout=2.0)

    assert calls == 1
    assert values == []
    assert len(errors) == 3
    assert all(isinstance(e, BoomError) for e in errors)

    # the failed result was not cached: a later call re-runs and can succeed
    assert calls == 1
    with pytest.raises(BoomError):
        boom("k")
    assert calls == 2
