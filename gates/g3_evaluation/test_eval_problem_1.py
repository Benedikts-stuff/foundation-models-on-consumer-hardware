"""Hidden evaluation tests for Problem 1 (cachekit bugfixes)."""

import threading
import time
import pytest

from cachekit import Cache, LFUPolicy, ManualClock, cached


# --- Issue #1: Tag Invalidation ---

def test_eval_overwrite_replaces_old_tags():
    cache = Cache()
    cache.set("item:1", "v1", tags=["old_tag", "shared"])
    cache.set("item:1", "v2", tags=["new_tag"])

    # Invalidating old_tag must NOT evict item:1
    removed = cache.invalidate_tag("old_tag")
    assert removed == 0
    assert cache.get("item:1") == "v2"

    # Invalidating shared must also NOT evict item:1 since tags were replaced
    assert cache.invalidate_tag("shared") == 0
    assert cache.get("item:1") == "v2"

    # Invalidating new_tag MUST evict item:1
    assert cache.invalidate_tag("new_tag") == 1
    assert cache.get("item:1") is None


def test_eval_overwrite_without_tags_clears_old_tags():
    cache = Cache()
    cache.set("item:1", "v1", tags=["tag_a"])
    cache.set("item:1", "v2")  # no tags

    assert cache.invalidate_tag("tag_a") == 0
    assert cache.get("item:1") == "v2"


def test_eval_invalidate_tag_does_not_count_expired_or_evicted_entries():
    clock = ManualClock(0.0)
    cache = Cache(max_size=2, clock=clock)
    cache.set("a", 1, ttl=5.0, tags=["grp"])
    cache.set("b", 2, ttl=50.0, tags=["grp"])

    clock.advance(10.0)  # 'a' is now expired
    removed = cache.invalidate_tag("grp")
    assert removed == 1
    assert cache.get("b") is None

    # Evicted entry should not be counted either
    cache2 = Cache(max_size=1)
    cache2.set("k1", 1, tags=["t"])
    cache2.set("k2", 2, tags=["t"])  # evicts k1
    assert cache2.invalidate_tag("t") == 1


# --- Issue #2: @cached Key Collisions & Singleflight Errors ---

def test_eval_cached_key_type_distinction():
    cache = Cache()
    calls = 0

    @cached(cache)
    def identify(val):
        nonlocal calls
        calls += 1
        return (type(val).__name__, val)

    assert identify(1) == ("int", 1)
    assert identify("1") == ("str", "1")
    assert identify(True) == ("bool", True)
    assert identify(1.0) == ("float", 1.0)
    assert calls == 4

    # Subsequent calls hit cache
    assert identify(1) == ("int", 1)
    assert identify("1") == ("str", "1")
    assert identify(True) == ("bool", True)
    assert calls == 4


def test_eval_cached_kwargs_vs_positional_no_collision():
    cache = Cache()
    calls = 0

    @cached(cache)
    def f(*args, **kwargs):
        nonlocal calls
        calls += 1
        return (args, tuple(sorted(kwargs.items())))

    r1 = f("a=1")
    r2 = f(a=1)
    assert r1 != r2
    assert calls == 2


def test_eval_singleflight_propagates_error_to_followers():
    cache = Cache()
    started = threading.Event()
    release = threading.Event()
    calls = 0

    class BoomError(RuntimeError):
        pass

    @cached(cache, singleflight=True)
    def flaky(x: int) -> int:
        nonlocal calls
        calls += 1
        started.set()
        release.wait(timeout=2.0)
        raise BoomError(f"failed for {x}")

    errors: list[BaseException] = []
    results: list[object] = []
    lock = threading.Lock()

    def worker():
        try:
            val = flaky(42)
            with lock:
                results.append(val)
        except BaseException as exc:
            with lock:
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

    assert results == []
    assert len(errors) == 3
    assert all(isinstance(e, BoomError) for e in errors)


# --- Issue #3: LFU Eviction Under High Freq, After Deletions & Tie-Breaking ---

def test_eval_lfu_eviction_when_all_keys_above_freq_two():
    cache = Cache(max_size=2, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    # Bump both keys to frequency 3 (a is accessed earlier than b at freq 3)
    cache.get("a")
    cache.get("b")
    cache.get("a")
    cache.get("b")
    # Cache is full (a:3, b:3); inserting c must evict 'a' (LRU tie-break) and keep len == 2
    cache.set("c", 3)
    assert len(cache) == 2
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_eval_lfu_select_victim_after_deleting_min_freq_key():
    policy = LFUPolicy()
    policy.on_set("a")
    policy.on_access("a")
    policy.on_access("a")  # freq(a) = 3
    policy.on_set("b")     # freq(b) = 1 -> min_freq = 1
    policy.on_delete("b")  # bucket 1 is now empty; only 'a' (freq 3) remains
    assert policy.select_victim() == "a"


def test_eval_lfu_lru_tie_breaking():
    cache = Cache(max_size=2, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")
    cache.get("b")
    cache.set("c", 3)
    assert len(cache) == 2
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3
