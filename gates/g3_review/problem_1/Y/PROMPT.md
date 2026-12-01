# Issue Report: Production Bugs in `cachekit` v0.4.2

## Context

`cachekit` is a mid-sized caching library used across several internal services. All existing unit tests pass (`pytest`), but three separate issues have been reported in production.

Your task is to **investigate the codebase, identify the root causes of all three bugs, fix them cleanly, and add regression tests** covering each bug and its edge cases.

---

## Reported Issues

### Issue #1: Tag Invalidation Evicts Unrelated Keys & Reports Wrong Counts
- When an existing cache entry is updated with `cache.set(key, new_value, tags=["new_tag"])`, it is later unexpectedly evicted when `cache.invalidate_tag("old_tag")` is called — even though the entry no longer carries `"old_tag"`.
- Additionally, `cache.invalidate_tag(tag)` sometimes returns a count higher than the number of live entries actually removed (for instance, counting entries that had already expired via TTL or been evicted earlier).

### Issue #2: `@cached` Key Collisions & Silent `None` on Concurrent Errors
- Functions decorated with `@cached` sometimes return the wrong cached result for distinct arguments — for example, calling `fetch(1)` followed by `fetch("1")` returns the cached result for `1`, and `fetch(1)` vs `fetch(True)` also collide.
- When stampede protection (`singleflight=True`) is enabled and multiple threads concurrently request the same uncached key, if the underlying function raises an exception, the leader thread receives the exception as expected, **but waiting follower threads silently receive `None`** instead of seeing the error.

### Issue #3: `LFUPolicy` Stops Evicting Under Higher Access Frequencies & After Deletions
- When a `Cache` is configured with `LFUPolicy` and reaches `max_size`, after keys are accessed multiple times (so all remaining keys have frequency > 2) or after low-frequency keys are deleted/invalidated, inserting new keys fails to evict existing entries and allows the cache to grow beyond `max_size` (and `LFUPolicy.select_victim()` returns `None` even when entries exist).
- Also verify that when multiple keys share the same lowest access frequency, `LFUPolicy` evicts the **least recently used** key among them.

---

## Requirements

1. Fix all three issues without breaking any existing public APIs or existing tests.
2. Keep changes clean, idiomatic, and well-structured within the existing architecture.
3. Add thorough regression tests in `tests/` for all three bugs.
4. Run `pytest` and ensure all tests pass.
