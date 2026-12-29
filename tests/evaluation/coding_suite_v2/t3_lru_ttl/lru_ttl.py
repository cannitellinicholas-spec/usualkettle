class LruTtlCache:
    """LRU cache with per-entry TTL using an injected clock function clock() -> float.
    - __init__(self, capacity: int, clock)
    - put(self, key, value, ttl: float) -> None  (evict expired/LRU if over capacity)
    - get(self, key, default=None) -> returns value or default if missing/expired (updates recency)
    - stats(self) -> dict with keys 'hits', 'misses', 'evictions', 'size' (live count)
    """
    raise NotImplementedError
