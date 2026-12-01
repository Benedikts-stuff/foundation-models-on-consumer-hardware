"""Regression tests for the three production bugs reported in cachekit v0.4.2."""

import threading
import time

import pytest

from cachekit import Cache, LFUPolicy, LRUPolicy, ManualClock, cached
from cachekit.utils import make_cache_key


# ---------------------------------------------------------------------------
# Issue #1: tag invalidation evicts unrelated keys & reports wrong counts
# ---------------------------------------------------------------------------


def test_retag_existing_entry_replaces_old_tags():
    cache = Cache()
    cache.set("user:1", "Alice", tags=["profile", "old_tag"])
    cache.set("user:1", "Alice v2", tags=["new_tag"])

    # The entry no longer carries "old_tag", so invalidating it must not evict it.
    assert cache.invalidate_tag("old_tag") == 0
    assert cache.get("user:1") == "Alice v2"

    assert cache.invalidate_tag("new_tag") == 1
    assert cache.get("user:1") is None


def test_retag_keeps_shared_tags_and_drops_unshared():
    cache = Cache()
    cache.set("k", "v1", tags=["shared", "old_only"])
    cache.set("k", "v2", tags=["shared", "new_only"])

    assert cache.invalidate_tag("old_only") == 0
    assert cache.get("k") == "v2"
    assert cache.invalidate_tag("new_only") == 1
    assert cache.get("k") is None
    # "shared" must not linger on a key that is already gone.
    assert cache.invalidate_tag("shared") == 0


def test_set_without_tags_clears_previous_tags():
    cache = Cache()
    cache.set("k", "v1", tags=["t"])
    cache.set("k", "v2")

    assert cache.invalidate_tag("t") == 0
    assert cache.get("k") == "v2"


def test_invalidated_key_dropped_from_other_tags():
    cache = Cache()
    cache.set("k", "v", tags=["t1", "t2"])

    assert cache.invalidate_tag("t1") == 1
    assert cache.get("k") is None
    # The key was removed from t2 as well, so t2 must report nothing.
    assert cache.invalidate_tag("t2") == 0


def test_invalidate_tag_counts_only_live_entries_expired():
    clock = ManualClock(0.0)
    cache = Cache(clock=clock)
    cache.set("live", 1, tags=["t"])
    cache.set("gone", 2, tags=["t"], ttl=5.0)

    clock.advance(6.0)  # "gone" has expired, "live" has no TTL

    assert cache.invalidate_tag("t") == 1
    assert cache.get("live") is None
    assert cache.get("gone") is None


def test_invalidate_tag_counts_only_live_entries_evicted():
    cache = Cache(max_size=2, eviction_policy=LRUPolicy())
    cache.set("a", 1, tags=["t"])
    cache.set("b", 2, tags=["t"])
    cache.set("c", 3)  # evicts "a" (least recently used)

    assert cache.invalidate_tag("t") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_invalidate_tag_counts_only_live_entries_deleted():
    cache = Cache()
    cache.set("a", 1, tags=["t"])
    cache.set("b", 2, tags=["t"])
    assert cache.delete("a") is True

    assert cache.invalidate_tag("t") == 1
    assert cache.get("b") is None


def test_expired_entry_releases_its_tags_on_get():
    clock = ManualClock(0.0)
    cache = Cache(clock=clock, default_ttl=10.0)
    cache.set("k", "v", tags=["t"])

    clock.advance(10.1)
    assert cache.get("k") is None  # lazy expiry
    # The tag index must not keep holding the expired key.
    assert cache.invalidate_tag("t") == 0


def test_expired_entry_releases_its_tags_on_contains():
    clock = ManualClock(0.0)
    cache = Cache(clock=clock, default_ttl=10.0)
    cache.set("k", "v", tags=["t"])

    clock.advance(10.1)
    assert "k" not in cache
    assert cache.invalidate_tag("t") == 0


def test_evicted_key_releases_its_tags():
    cache = Cache(max_size=2, eviction_policy=LRUPolicy())
    cache.set("a", 1, tags=["t"])
    cache.set("b", 2, tags=["t"])
    cache.set("c", 3)  # evicts "a"

    # "a" must no longer be reachable through its tag.
    assert cache.invalidate_tag("t") == 1
    assert cache.get("b") is None
    assert len(cache) == 1


# ---------------------------------------------------------------------------
# Issue #2: @cached key collisions & silent None on concurrent errors
# ---------------------------------------------------------------------------


def test_make_cache_key_distinguishes_types():
    keys = [
        make_cache_key("fetch", (1,), {}),
        make_cache_key("fetch", ("1",), {}),
        make_cache_key("fetch", (True,), {}),
        make_cache_key("fetch", (False,), {}),
        make_cache_key("fetch", (0,), {}),
        make_cache_key("fetch", (1.0,), {}),
        make_cache_key("fetch", (None,), {}),
        make_cache_key("fetch", (b"1",), {}),
    ]
    assert len(set(keys)) == len(keys)


def test_make_cache_key_distinguishes_string_bool_reps():
    # str(True) == str("True") == "True" under the old str()-based key.
    keys = [
        make_cache_key("fetch", (True,), {}),
        make_cache_key("fetch", ("True",), {}),
        make_cache_key("fetch", (False,), {}),
        make_cache_key("fetch", ("False",), {}),
    ]
    assert len(set(keys)) == len(keys)


def test_make_cache_key_stable_and_order_independent_for_kwargs():
    assert make_cache_key("f", (1, "x"), {"b": 2, "a": "y"}) == make_cache_key(
        "f", (1, "x"), {"a": "y", "b": 2}
    )
    assert make_cache_key("f", (1,), {}) != make_cache_key("f", (1, "x"), {})
    assert make_cache_key("f", (1,), {"a": 2}) != make_cache_key("f", (1, 2), {})


def test_make_cache_key_distinguishes_values_containing_separators():
    # The old "|".join(str(arg)) layout let values containing "|" or "="
    # collide with the structural separators.
    k = make_cache_key
    assert k("f", ("a|b",), {}) != k("f", ("a", "b"), {})
    assert k("f", ("a|b",), {}) != k("f", ("a", "b|"), {})
    assert k("f", ("s:a\\|b",), {}) != k("f", ("s:a", "b"), {})
    assert k("f", (), {"a": "b|c=d"}) != k("f", (), {"a": "b", "c": "d"})
    assert k("f", (), {"a": "b=c"}) != k("f", (), {"a": "b", "c": None})


def test_cached_decorator_no_cross_type_collisions():
    cache = Cache()
    calls = []

    @cached(cache)
    def fetch(x):
        calls.append(x)
        return f"value-for-{type(x).__name__}-({x!r})"

    assert fetch(1) == "value-for-int-(1)"
    assert fetch("1") == "value-for-str-('1')"
    assert fetch(True) == "value-for-bool-(True)"
    assert calls == [1, "1", True]

    # Repeats must be cache hits, not recomputations.
    assert fetch(1) == "value-for-int-(1)"
    assert fetch("1") == "value-for-str-('1')"
    assert fetch(True) == "value-for-bool-(True)"
    assert calls == [1, "1", True]


def test_cached_decorator_long_args_still_distinguished():
    cache = Cache()
    calls = []

    @cached(cache)
    def fetch(payload: str) -> str:
        calls.append(payload)
        return payload

    a = "x" * 200
    b = "y" * 200
    assert fetch(a) == a
    assert fetch(b) == b
    assert calls == [a, b]
    assert fetch(a) == a
    assert calls == [a, b]


def test_singleflight_error_propagates_to_follower_threads():
    cache = Cache()
    calls = 0
    started = threading.Event()
    release = threading.Event()
    outcomes = []

    @cached(cache, singleflight=True)
    def boom(item_id: str) -> str:
        nonlocal calls
        calls += 1
        started.set()
        release.wait(timeout=5.0)
        raise RuntimeError(f"boom:{item_id}")

    def call():
        try:
            value = boom("abc")
        except RuntimeError as exc:
            outcomes.append(("error", str(exc)))
        else:
            outcomes.append(("value", value))

    leader = threading.Thread(target=call)
    leader.start()
    assert started.wait(timeout=2.0)

    followers = [threading.Thread(target=call) for _ in range(3)]
    for follower in followers:
        follower.start()
    time.sleep(0.05)  # let the followers attach to the inflight entry
    release.set()

    leader.join(timeout=5.0)
    for follower in followers:
        follower.join(timeout=5.0)

    # Every participant, follower included, must see the error -- not None.
    assert len(outcomes) == 4
    assert all(status == "error" and msg == "boom:abc" for status, msg in outcomes)
    assert calls == 1

    # A failed call must not be cached: retrying re-runs the function.
    with pytest.raises(RuntimeError, match="boom:abc"):
        boom("abc")
    assert calls == 2


def test_singleflight_followers_receives_none_result_on_success():
    cache = Cache()
    calls = 0
    started = threading.Event()
    release = threading.Event()

    @cached(cache, singleflight=True)
    def nothing() -> None:
        nonlocal calls
        calls += 1
        started.set()
        release.wait(timeout=5.0)
        return None

    results = []

    def call():
        results.append(nothing())

    leader = threading.Thread(target=call)
    leader.start()
    assert started.wait(timeout=2.0)

    followers = [threading.Thread(target=call) for _ in range(2)]
    for follower in followers:
        follower.start()
    time.sleep(0.05)
    release.set()

    leader.join(timeout=5.0)
    for follower in followers:
        follower.join(timeout=5.0)

    assert results == [None, None, None]
    assert calls == 1
    # The None result is a legitimate cache hit afterwards.
    assert nothing() is None
    assert calls == 1


# ---------------------------------------------------------------------------
# Issue #3: LFUPolicy stops evicting under higher frequencies & after deletions
# ---------------------------------------------------------------------------


def test_lfu_policy_select_victim_after_accesses_raise_all_frequencies():
    policy = LFUPolicy()
    policy.on_set("a")
    policy.on_set("b")
    policy.on_set("c")
    for _ in range(3):
        for key in ("a", "b", "c"):
            policy.on_access(key)

    # Every key now sits at frequency 4; the policy must still pick a victim.
    victim = policy.select_victim()
    assert victim is not None
    assert victim in {"a", "b", "c"}


def test_lfu_policy_select_victim_after_deletions():
    policy = LFUPolicy()
    policy.on_set("a")
    policy.on_set("b")
    policy.on_set("c")
    policy.on_delete("a")
    policy.on_access("b")
    policy.on_access("b")
    policy.on_access("c")
    policy.on_access("c")

    assert policy.select_victim() == "b"  # LRU within the freq-3 bucket
    policy.on_delete("b")
    assert policy.select_victim() == "c"
    policy.on_delete("c")
    assert policy.select_victim() is None


def test_lfu_evicts_when_all_keys_are_high_frequency():
    cache = Cache(max_size=3, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    for _ in range(3):
        cache.get("a")
        cache.get("b")
        cache.get("c")

    # Pre-fix, select_victim() returned None here and the cache grew to 4.
    cache.set("d", 4)
    assert len(cache) == 3
    # All three old keys sat in the same freq-4 bucket; "a" was least recently
    # promoted to that frequency and must be the victim.
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert cache.get("d") == 4


def test_lfu_evicts_after_deletion_of_low_freq_keys():
    cache = Cache(max_size=3, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    for _ in range(2):
        cache.get("a")
        cache.get("b")
        cache.get("c")
    assert cache.delete("a") is True

    cache.set("d", 4)
    cache.get("d")
    cache.get("d")
    cache.set("e", 5)

    assert len(cache) == 3
    # "b" was least recently promoted to the freq-3 bucket.
    assert cache.get("b") is None
    assert cache.get("c") == 3
    assert cache.get("d") == 4
    assert cache.get("e") == 5


def test_lfu_evicts_least_recently_used_among_equal_lowest_frequency():
    cache = Cache(max_size=3, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)

    cache.get("b")  # "b" moves to freq 2, leaving "a" and "c" at freq 1
    cache.set("d", 4)  # must evict "a": least recently used among freq-1 keys

    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert cache.get("d") == 4


def test_lfu_cache_never_exceeds_max_size_under_mixed_workload():
    cache = Cache(max_size=4, eviction_policy=LFUPolicy())
    for i in range(120):
        key = f"k{i % 6}"
        if i % 3 == 0:
            cache.get(key)
        if i % 11 == 0:
            cache.delete(key)
        cache.set(key, i)
        assert len(cache) <= 4


def test_lfu_invalidate_tag_then_insert_still_evicts():
    cache = Cache(max_size=3, eviction_policy=LFUPolicy())
    cache.set("a", 1, tags=["t"])
    cache.set("b", 2, tags=["t"])
    cache.set("c", 3)
    for _ in range(2):
        cache.get("a")
        cache.get("b")
        cache.get("c")

    assert cache.invalidate_tag("t") == 2  # a, b
    cache.set("d", 4)
    cache.set("e", 5)

    assert len(cache) <= 3
    assert cache.get("a") is None
    assert cache.get("b") is None
