#!/usr/bin/env python3
"""Write a tiny GGUF v3 with named tensors for the UK-047 auditor test."""
from __future__ import annotations

import struct
from pathlib import Path


def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, tensors: list[tuple[str, int, list[int]]]) -> None:
    # tensors: (name, ggml_type, dims)
    kv = b""
    n_kv = 0
    infos = b""
    offset = 0
    align = 32
    payloads = []
    for name, ttype, dims in tensors:
        infos += _str(name)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", ttype)
        infos += struct.pack("<Q", offset)
        nbytes = 4
        for d in dims:
            nbytes *= d
        # dummy payload; auditor never reads tensor bytes
        pad = (align - (nbytes % align)) % align
        payloads.append(b"\x00" * (nbytes + pad))
        offset += nbytes + pad
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), n_kv) + kv + infos
    pad = (align - (len(header) % align)) % align
    path.write_bytes(header + b"\x00" * pad + b"".join(payloads))
