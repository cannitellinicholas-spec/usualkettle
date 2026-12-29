"""Preflight only. The caller owns the exclusive benchmark window and watchdog."""
import json
from http.client import HTTPConnection
from urllib.parse import urlsplit


def inspect_endpoint(url, expected):
    addr = urlsplit(url)
    if (addr.scheme != 'http' or not addr.hostname or not addr.port or addr.username is not None
            or addr.path not in ('', '/') or addr.query or addr.fragment or not expected):
        raise ValueError("an explicit HTTP host, port and model are required")

    def fetch(path):
        conn = HTTPConnection(addr.hostname, addr.port, timeout=2)
        try:
            conn.request("GET", path)
            res = conn.getresponse()
            if res.status != 200:
                raise ValueError(f"{path} returned {res.status}")
            return json.loads(res.read(1024 * 1024))
        finally:
            conn.close()

    models = fetch('/v1/models')
    rows = models.get('data') if isinstance(models, dict) else None
    if not (isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict)
            and rows[0].get('id') == expected):
        raise ValueError("model identity mismatch")
    slots = fetch('/slots')
    if not (isinstance(slots, list) and slots and all(
        isinstance(s, dict) and s.get('is_processing') is False and
        type(s.get('id')) is int and s['id'] >= 0 for s in slots
    ) and len({s['id'] for s in slots}) == len(slots)):
        raise ValueError("busy or invalid slot list")
    return len(slots)
