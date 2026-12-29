from collections import OrderedDict


class LruTtlCache:
    """Reference LRU cache with per-entry TTL; stats() purges expired entries to report live count."""

    def __init__(self, capacity: int, clock):
        self._capacity = capacity
        self._clock = clock
        self._cache = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def _purge_expired(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._cache.items() if exp <= now]
        for k in expired:
            del self._cache[k]
            self._evictions += 1

    def put(self, key, value, ttl: float) -> None:
        now = self._clock()
        self._purge_expired(now)
        if key in self._cache:
            self._cache[key] = (value, now + ttl)
            self._cache.move_to_end(key)
            return
        while self._capacity > 0 and len(self._cache) >= self._capacity:
            self._cache.popitem(last=False)
            self._evictions += 1
        if self._capacity > 0:
            self._cache[key] = (value, now + ttl)

    def get(self, key, default=None):
        now = self._clock()
        if key not in self._cache:
            self._misses += 1
            return default
        value, exp = self._cache[key]
        if exp <= now:
            del self._cache[key]
            self._misses += 1
            return default
        self._cache.move_to_end(key)
        self._hits += 1
        return value

    def stats(self) -> dict[str, int]:
        now = self._clock()
        self._purge_expired(now)
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "size": len(self._cache),
        }
