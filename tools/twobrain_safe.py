"""UK-234. Bounded speculation only for explicitly registered read-only operations."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Lock

READ_ONLY = frozenset({"read_file", "grep", "list_dir"})


class SafeSpeculator:
    def __init__(self, tools, limit=4):
        self.tools = {n: (fn, tuple(required), stamp)
                      for n, (fn, required, stamp) in tools.items() if n in READ_ONLY}
        self.pool = ThreadPoolExecutor(max_workers=limit)
        self.lock = Lock()
        self.limit = limit
        self.hot = {}

    def maybe_complete(self, name, args, closed):
        if not closed or name not in self.tools or not isinstance(args, dict):
            return
        fn, required, stamp = self.tools[name]
        if not set(required).issubset(args):
            return
        # Optional arguments, including ranges, also affect the result.
        key = name, json.dumps(args, sort_keys=True, allow_nan=False)
        snapshot = json.loads(key[1])
        version = stamp(snapshot)
        with self.lock:
            if key not in self.hot and len(self.hot) < self.limit:
                self.hot[key] = version, self.pool.submit(fn, snapshot)

    def resolve(self, name, args):
        fn, required, stamp = self.tools[name]
        if not set(required).issubset(args):
            raise ValueError("incomplete arguments")
        key = name, json.dumps(args, sort_keys=True, allow_nan=False)
        with self.lock:
            hit = self.hot.pop(key, None)
        if hit:
            value = hit[1].result()
            if hit[0] == stamp(args):
                return value, True
        return fn(args), False

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.hot.clear()
