from cachekit import Cache, LRUPolicy, ManualClock


def test_invalidate_tag_basic():
    cache = Cache()
    cache.set("u:1", "Alice", tags=["users", "active"])
    cache.set("u:2", "Bob", tags=["users"])
    cache.set("p:1", "Post", tags=["posts"])

    removed = cache.invalidate_tag("users")
    assert removed == 2
    assert cache.get("u:1") is None
    assert cache.get("u:2") is None
    assert cache.get("p:1") == "Post"


def test_invalidate_prefix():
    cache = Cache()
    cache.set("session:1", "s1")
    cache.set("session:2", "s2")
    cache.set("profile:1", "p1")

    removed = cache.invalidate_prefix("session:")
    assert removed == 2
    assert cache.get("session:1") is None
    assert cache.get("profile:1") == "p1"


def test_set_with_new_tags_replaces_old_tags():
    cache = Cache()
    cache.set("u:1", "Alice", tags=["old_tag", "users"])
    cache.set("u:1", "Alice2", tags=["new_tag"])

    removed = cache.invalidate_tag("old_tag")
    assert removed == 0
    assert cache.get("u:1") == "Alice2"

    assert cache.invalidate_tag("users") == 0
    assert cache.get("u:1") == "Alice2"

    assert cache.invalidate_tag("new_tag") == 1
    assert cache.get("u:1") is None


def test_set_without_tags_clears_previous_tags():
    cache = Cache()
    cache.set("k", 1, tags=["t"])
    cache.set("k", 2)

    assert cache.invalidate_tag("t") == 0
    assert cache.get("k") == 2


def test_invalidate_tag_counts_only_live_entries_after_expiry():
    clock = ManualClock(0.0)
    cache = Cache(default_ttl=10.0, clock=clock)
    cache.set("dead", 1, tags=["t"])
    cache.set("live", 2, tags=["t"])
    clock.advance(5.0)
    cache.set("live", 2, tags=["t"])  # refresh: expires at t=15
    clock.advance(6.0)  # "dead" expired at t=10, "live" still valid

    assert cache.invalidate_tag("t") == 1
    assert len(cache) == 0
    assert cache.get("live") is None


def test_invalidate_tag_does_not_count_evicted_keys():
    cache = Cache(max_size=2, eviction_policy=LRUPolicy())
    cache.set("a", 1, tags=["t"])
    cache.set("b", 2, tags=["t"])
    cache.set("c", 3)  # evicts "a" (LRU)

    assert cache.invalidate_tag("t") == 1  # only "b" is live
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_invalidate_tag_does_not_count_lazily_expired_keys():
    clock = ManualClock(0.0)
    cache = Cache(default_ttl=10.0, clock=clock)
    cache.set("k", 1, tags=["t"])
    clock.advance(11.0)

    assert cache.get("k") is None  # lazy expiration
    assert cache.invalidate_tag("t") == 0
    assert len(cache) == 0


def test_invalidate_tag_cleans_shared_key_from_other_tags():
    cache = Cache()
    cache.set("k", 1, tags=["t1", "t2"])
    cache.set("m", 2, tags=["t2"])

    assert cache.invalidate_tag("t1") == 1
    assert cache.get("k") is None

    assert cache.invalidate_tag("t2") == 1  # only "m" remains
    assert cache.get("m") is None


def test_invalidate_tag_unknown_tag():
    cache = Cache()
    assert cache.invalidate_tag("never-seen") == 0
