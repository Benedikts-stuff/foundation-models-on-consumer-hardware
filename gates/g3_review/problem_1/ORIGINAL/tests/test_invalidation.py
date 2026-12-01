from cachekit import Cache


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
