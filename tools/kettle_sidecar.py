"""UK-195. Snapshot and verify an already packed immutable payload, in bounded memory."""
import argparse
from contextlib import contextmanager
import hashlib
import mmap
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

HEADER = struct.Struct("<8sQ32s")
MAGIC = b"KETTLE02"
ALIGN = 2 * 1024 * 1024
CHUNK = 1024 * 1024


def digest(stream, sink=None):
    sha = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(CHUNK), b""):
        size += len(block)
        sha.update(block)
        if sink:
            sink.write(block)
    if not size:
        raise ValueError("empty payload")
    return size, sha.digest()


def write_sidecar(src, dst):
    out = Path(dst)
    if out.is_symlink() or (out.exists() and os.path.samefile(src, dst)):
        raise ValueError("unsafe destination")
    if out.exists():
        with out.open("rb") as prev:
            if prev.read(8) != MAGIC:
                raise ValueError("refusing to replace a different format")
    temp = None
    try:
        with open(src, "rb") as raw, NamedTemporaryFile(dir=out.parent, delete=False) as fp:
            temp = fp.name
            stat = os.fstat(raw.fileno())
            fp.seek(ALIGN)
            size, fingerprint = digest(raw, fp)
            current = os.stat(src)
            if (size, stat.st_mtime_ns, stat.st_ino) != (current.st_size, current.st_mtime_ns, current.st_ino):
                raise ValueError("source changed during snapshot")
            fp.seek(0)
            fp.write(HEADER.pack(MAGIC, size, fingerprint))
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(temp, out)
        temp = None
    finally:
        if temp:
            Path(temp).unlink(missing_ok=True)


@contextmanager
def map_sidecar(src, dst):
    with open(dst, "rb") as fp:
        header = fp.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError("short header")
        magic, length, expected = HEADER.unpack(header)
        if magic != MAGIC or not length or os.fstat(fp.fileno()).st_size != length + ALIGN:
            raise ValueError("invalid header or length")
        with open(src, "rb") as raw:
            if digest(raw) != (length, expected):
                raise ValueError("stale source")
        with mmap.mmap(fp.fileno(), length, access=mmap.ACCESS_READ, offset=ALIGN) as view:
            if hashlib.sha256(view).digest() != expected:
                raise ValueError("damaged payload")
            yield view


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("operation", choices=["pack", "check"])
    ap.add_argument("source")
    ap.add_argument("sidecar")
    args = ap.parse_args()
    if args.operation == "pack":
        write_sidecar(args.source, args.sidecar)
    with map_sidecar(args.source, args.sidecar) as mapped:
        print("verified bytes", len(mapped))
