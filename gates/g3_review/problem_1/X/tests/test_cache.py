from cachekit import (
    Cache,
    LFUPolicy,
    LRUPolicy,
    ManualClock,
    MemoryBackend,
    NamespacedBackend,
)
from cachekit.serializer import JsonSerializer


def test_basic_set_get_delete():
    cache = Cache()
    cache.set("a", 1)
    assert cache.get("a") == 1
    assert "a" in cache
    assert cache.get("missing", "fallback") == "fallback"
    assert cache.delete("a") is True
    assert cache.delete("a") is False
    assert cache.get("a") is None


def test_ttl_expiration():
    clock = ManualClock(100.0)
    cache = Cache(default_ttl=10.0, clock=clock)
    cache.set("k", "v")
    assert cache.get("k") == "v"

    clock.advance(9.9)
    assert cache.get("k") == "v"

    clock.advance(0.2)
    assert cache.get("k") is None
    snap = cache.stats.snapshot()
    assert snap.expirations == 1


def test_lru_eviction():
    cache = Cache(max_size=2, eviction_policy=LRUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # 'a' is now most recently used
    cache.set("c", 3)  # should evict 'b'
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3


def test_lfu_basic_eviction():
    cache = Cache(max_size=2, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")
    cache.get("a")
    cache.set("c", 3)  # 'b' has freq 1, 'a' has freq 3 -> evict 'b'
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3


def test_namespaced_backend_and_json_serializer():
    shared = MemoryBackend()
    c1 = Cache(backend=NamespacedBackend(shared, "svc1"), serializer=JsonSerializer(compress=True))
    c2 = Cache(backend=NamespacedBackend(shared, "svc2"), serializer=JsonSerializer(compress=True))

    c1.set("user", {"id": 1, "name": "Alice"})
    c2.set("user", {"id": 2, "name": "Bob"})

    assert c1.get("user") == {"id": 1, "name": "Alice"}
    assert c2.get("user") == {"id": 2, "name": "Bob"}
    c1.clear()
    assert c1.get("user") is None
    assert c2.get("user") == {"id": 2, "name": "Bob"}


def test_lfu_eviction_when_all_keys_have_high_frequency():
    cache = Cache(max_size=2, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    for _ in range(3):
        cache.get("a")
        cache.get("b")
    # both keys now at frequency 4; "a" is the LRU of the two
    cache.set("c", 3)  # must evict "a"
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert len(cache) == 2


def test_lfu_eviction_after_low_frequency_key_deleted():
    cache = Cache(max_size=3, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    cache.get("b")
    cache.get("b")  # b -> freq 3
    cache.get("c")
    cache.get("c")  # c -> freq 3
    cache.delete("a")  # delete the only low-frequency key

    cache.set("d", 4)
    cache.get("d")
    cache.get("d")  # d -> freq 3; cache at capacity again, all keys at freq 3
    cache.set("e", 5)  # must evict "b" (LRU among freq-3 keys)
    assert cache.get("a") is None
    assert cache.get("b") is None
    assert cache.get("c") == 3
    assert cache.get("d") == 4
    assert cache.get("e") == 5
    assert len(cache) == 3


def test_lfu_eviction_after_low_frequency_keys_invalidated():
    cache = Cache(max_size=2, eviction_policy=LFUPolicy())
    cache.set("a", 1, tags=["t"])
    cache.set("b", 2, tags=["t"])
    cache.set("c", 3)  # evicts "a"
    cache.get("c")
    cache.get("c")  # c -> freq 3
    cache.get("b")
    cache.get("b")  # b -> freq 3
    assert cache.invalidate_tag("t") == 1  # removes "b" ("a" was already evicted)

    cache.set("d", 4)
    cache.get("d")
    cache.get("d")  # d -> freq 3
    cache.set("e", 5)  # all keys at freq 3; "c" is the LRU -> must evict "c"
    assert cache.get("c") is None
    assert cache.get("d") == 4
    assert cache.get("e") == 5
    assert len(cache) == 2


def test_lfu_lru_tie_breaking():
    cache = Cache(max_size=3, eviction_policy=LFUPolicy())
    cache.set("a", 1)
    cache.get("a")
    cache.set("b", 2)
    cache.get("b")
    cache.set("c", 3)
    cache.get("c")
    # all keys at frequency 2; "a" was used least recently
    cache.set("d", 4)
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert cache.get("d") == 4
    assert len(cache) == 3
