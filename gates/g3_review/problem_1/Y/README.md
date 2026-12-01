# cachekit

A lightweight, zero-dependency Python caching library supporting:

- Pluggable storage backends (`MemoryBackend`, `NamespacedBackend`)
- Eviction policies (`LRUPolicy`, `LFUPolicy`)
- Deterministic TTL expiration via injectable `Clock`
- Tag-based & prefix-based invalidation
- `@cached` decorator with stampede protection (singleflight)
- Hit/miss/eviction statistics

## Running Tests

```bash
pytest
```
