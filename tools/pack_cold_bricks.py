#!/usr/bin/env python3
"""Pack synthetic or real MoE [gate|up|down] expert tensors into 4 KiB-aligned
.kettle.cold brick files plus binary (.kettle.cold.idx) and JSON (.kettle.cold.json) manifests.

Binary layout matches include/kettle/uring_pager.hpp byte-for-byte:
  - ColdManifestHeader: 64 bytes (<Q6IQ2I16s), magic = b"UKTCOLD1" (0x31444C4F43544B55 LE)
  - ColdBrickMeta[]:    64 bytes each (<Q10Ii3I), 4 KiB-aligned offset & size, 64 B-aligned [gate|up|down]
  - Castagnoli CRC32C:  reflected polynomial 0x82F63B78 ("123456789" -> 0xE3069283)

Pure Python 3 stdlib — zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import struct
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


COLD_ALIGN_4K = 4096
TENSOR_ALIGN_64 = 64
COLD_MANIFEST_MAGIC = 0x31444C4F43544B55  # b"UKTCOLD1" little-endian
COLD_MANIFEST_VERSION = 1
COLD_BRICK_FLAG_VALID = 1

HEADER_FMT = "<Q6IQ2I16s"
BRICK_FMT = "<Q10Ii3I"
assert struct.calcsize(HEADER_FMT) == 64
assert struct.calcsize(BRICK_FMT) == 64

QUANT_FORMATS: Dict[str, int] = {
    "raw": 0,
    "r4k4_kq3s": 1,
    "r4k4_kq2_128s": 2,
    "r8k4_kq3s": 3,
    "r8k4_kq2_128s": 4,
    "kq2_128_sym": 5,
    "kq3_64_gfni": 6,
    "tc64_wht64": 7,
    "klat_e8_gosset": 8,
}
QUANT_FORMAT_NAMES: Dict[int, str] = {v: k for k, v in QUANT_FORMATS.items()}


def _build_crc32c_table() -> Tuple[int, ...]:
    poly = 0x82F63B78
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ poly) if (c & 1) else (c >> 1)
        table.append(c)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Compute Castagnoli CRC32C (bit-identical to kettle::crc32c)."""
    table = _CRC32C_TABLE
    crc = (~init) & 0xFFFFFFFF
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


assert crc32c(b"123456789") == 0xE3069283, "CRC32C self-test failed"


def align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def compute_slot_stride(max_brick_bytes: int) -> int:
    """Matches KettleUringExpertPager::compute_slot_stride (+0xB000 DDR4 bank coloring)."""
    return ((max_brick_bytes + 0xFFFF) & ~0xFFFF) + 0xB000


def estimate_quant_matrix_bytes(fmt: str, rows: int, cols: int) -> int:
    """Estimate packed tensor bytes for UsualKettle sub-4-bit formats."""
    if fmt == "r4k4_kq3s":
        return math.ceil(rows / 4) * math.ceil(cols / 64) * 104
    if fmt == "r4k4_kq2_128s":
        n128 = cols // 128
        tail64 = 1 if (cols % 128) > 0 else 0
        return math.ceil(rows / 4) * (n128 * 136 + tail64 * 72)
    if fmt == "r8k4_kq3s":
        return math.ceil(rows / 8) * math.ceil(cols / 64) * 208
    if fmt == "r8k4_kq2_128s":
        n128 = cols // 128
        tail64 = 1 if (cols % 128) > 0 else 0
        return math.ceil(rows / 8) * (n128 * 272 + tail64 * 144)
    if fmt == "kq2_128_sym":
        n128 = cols // 128
        tail64 = 1 if (cols % 128) > 0 else 0
        return rows * (n128 * 34 + tail64 * 18)
    if fmt == "kq3_64_gfni":
        return rows * math.ceil(cols / 64) * 28
    if fmt == "tc64_wht64":
        g = math.ceil(cols / 64)
        return rows * (2 + g * 16 + ((3 * g + 7) // 8))
    if fmt == "klat_e8_gosset":
        return rows * math.ceil(cols / 128) * 36
    # Default "raw" (FP16)
    return rows * cols * 2


def read_tensor_payload(path: Path,
                        offset: Optional[int] = None,
                        size: Optional[int] = None) -> bytes:
    """Read raw tensor bytes, optional file slice (GGUF/safetensors), or NumPy .npy payload."""
    if offset is not None or size is not None:
        start = offset or 0
        with path.open("rb") as f:
            f.seek(start)
            data = f.read() if size is None else f.read(size)
        if size is not None and len(data) != size:
            raise ValueError(
                f"Short slice read from {path} (offset={start}, want={size}, got={len(data)})"
            )
        return data

    raw = path.read_bytes()
    if path.suffix.lower() == ".npy" and raw[:6] == b"\x93NUMPY":
        major = raw[6]
        if major == 1:
            hdr_len = struct.unpack_from("<H", raw, 8)[0]
            data_off = 10 + hdr_len
        elif major in (2, 3):
            hdr_len = struct.unpack_from("<I", raw, 8)[0]
            data_off = 12 + hdr_len
        else:
            raise ValueError(f"Unsupported .npy version {major} in {path}")
        return raw[data_off:]
    return raw


def _rand_bytes(rng: random.Random, n: int) -> bytes:
    if hasattr(rng, "randbytes"):
        return rng.randbytes(n)
    return bytes(rng.getrandbits(8) for _ in range(n))


def pack_brick_bytes(gate: bytes, up: bytes, down: bytes) -> Tuple[bytes, int, int, int, int]:
    """Pack [gate|up|down] with 64 B internal alignment and 4 KiB outer alignment."""
    gate_off = 0
    up_off = align_up(gate_off + len(gate), TENSOR_ALIGN_64)
    down_off = align_up(up_off + len(up), TENSOR_ALIGN_64)
    payload_bytes = down_off + len(down)
    aligned_bytes_4k = max(COLD_ALIGN_4K, align_up(payload_bytes, COLD_ALIGN_4K))

    buf = bytearray(aligned_bytes_4k)
    buf[gate_off : gate_off + len(gate)] = gate
    buf[up_off : up_off + len(up)] = up
    buf[down_off : down_off + len(down)] = down
    return bytes(buf), gate_off, up_off, down_off, payload_bytes


def derive_output_paths(output_arg: str) -> Tuple[Path, Path, Path]:
    p = Path(output_arg)
    s = str(p)
    if s.endswith(".kettle.cold"):
        cold_path = p
        idx_path = Path(s + ".idx")
        json_path = Path(s + ".json")
    else:
        cold_path = Path(s + ".kettle.cold")
        idx_path = Path(s + ".kettle.cold.idx")
        json_path = Path(s + ".kettle.cold.json")
    return cold_path, idx_path, json_path


def write_cold_bundle(
    cold_path: Path,
    idx_path: Path,
    json_path: Path,
    num_layers: int,
    num_experts_per_layer: int,
    quant_format: int,
    brick_items: Iterable[Tuple[int, int, bytes, bytes, bytes]],
) -> dict:
    """Stream bricks into .kettle.cold and emit both .idx binary and .json manifests."""
    cold_path.parent.mkdir(parents=True, exist_ok=True)
    records_bin = bytearray()
    records_json: List[dict] = []

    file_offset = 0
    max_brick_4k = 0
    max_layer_seen = -1
    max_expert_seen = -1

    with cold_path.open("wb") as f_cold:
        for layer, expert_id, gate, up, down in brick_items:
            if layer < 0 or expert_id < 0:
                raise ValueError(f"Negative layer/expert_id: ({layer}, {expert_id})")
            assert (file_offset % COLD_ALIGN_4K) == 0

            brick_bytes, gate_off, up_off, down_off, payload_bytes = pack_brick_bytes(
                gate, up, down
            )
            aligned_4k = len(brick_bytes)
            assert (aligned_4k % COLD_ALIGN_4K) == 0

            brick_crc = crc32c(brick_bytes)
            f_cold.write(brick_bytes)

            rec = struct.pack(
                BRICK_FMT,
                file_offset,
                aligned_4k,
                gate_off,
                up_off,
                down_off,
                len(gate),
                len(up),
                len(down),
                payload_bytes,
                brick_crc,
                layer,
                expert_id,
                quant_format,
                COLD_BRICK_FLAG_VALID,
                0,
            )
            records_bin.extend(rec)
            records_json.append(
                {
                    "layer": layer,
                    "expert_id": expert_id,
                    "file_offset_4k": file_offset,
                    "aligned_bytes_4k": aligned_4k,
                    "gate_off": gate_off,
                    "up_off": up_off,
                    "down_off": down_off,
                    "gate_bytes": len(gate),
                    "up_bytes": len(up),
                    "down_bytes": len(down),
                    "payload_bytes": payload_bytes,
                    "crc32c": f"0x{brick_crc:08x}",
                    "quant_format": QUANT_FORMAT_NAMES.get(quant_format, str(quant_format)),
                    "flags": COLD_BRICK_FLAG_VALID,
                }
            )

            file_offset += aligned_4k
            max_brick_4k = max(max_brick_4k, aligned_4k)
            max_layer_seen = max(max_layer_seen, layer)
            max_expert_seen = max(max_expert_seen, expert_id)

    final_layers = max(num_layers, max_layer_seen + 1)
    final_experts = max(num_experts_per_layer, max_expert_seen + 1)
    table_crc = crc32c(records_bin) if records_bin else 0

    header_bin = struct.pack(
        HEADER_FMT,
        COLD_MANIFEST_MAGIC,
        COLD_MANIFEST_VERSION,
        final_layers,
        final_experts,
        len(records_json),
        max_brick_4k,
        COLD_ALIGN_4K,
        file_offset,
        table_crc,
        0,
        b"\x00" * 16,
    )

    with idx_path.open("wb") as f_idx:
        f_idx.write(header_bin)
        f_idx.write(records_bin)

    slot_stride = compute_slot_stride(max_brick_4k) if max_brick_4k > 0 else 0
    bounce_arena_min = align_up(16 * slot_stride, 2 * 1024 * 1024) if slot_stride > 0 else 0

    manifest_json = {
        "magic": "UKTCOLD1",
        "version": COLD_MANIFEST_VERSION,
        "cold_file": cold_path.name,
        "idx_file": idx_path.name,
        "align_bytes": COLD_ALIGN_4K,
        "tensor_align_bytes": TENSOR_ALIGN_64,
        "num_layers": final_layers,
        "num_experts_per_layer": final_experts,
        "num_cold_bricks": len(records_json),
        "max_brick_bytes_4k": max_brick_4k,
        "cold_file_bytes": file_offset,
        "table_crc32c": f"0x{table_crc:08x}",
        "recommended_slot_stride_bytes": slot_stride,
        "recommended_bounce_arena_bytes": bounce_arena_min,
        "quant_format": QUANT_FORMAT_NAMES.get(quant_format, str(quant_format)),
        "bricks": records_json,
    }
    json_path.write_text(json.dumps(manifest_json, indent=2) + "\n", encoding="utf-8")
    return manifest_json


def verify_cold_bundle(cold_path: Path, idx_path: Path) -> Tuple[int, int]:
    """Verify binary manifest header, table CRC32C, 4 KiB alignment, and every brick CRC32C."""
    idx_raw = idx_path.read_bytes()
    if len(idx_raw) < 64:
        raise ValueError(f"Manifest too small: {idx_path}")

    (
        magic,
        version,
        num_layers,
        num_experts,
        num_bricks,
        max_brick_4k,
        align_bytes,
        cold_file_bytes,
        table_crc,
        _hdr_flags,
        _reserved,
    ) = struct.unpack_from(HEADER_FMT, idx_raw, 0)

    if magic != COLD_MANIFEST_MAGIC:
        raise ValueError(f"Bad manifest magic: 0x{magic:016x}")
    if version != COLD_MANIFEST_VERSION:
        raise ValueError(f"Unsupported manifest version: {version}")
    if align_bytes != COLD_ALIGN_4K:
        raise ValueError(f"Unexpected alignment: {align_bytes}")

    expected_idx_size = 64 + num_bricks * 64
    if len(idx_raw) != expected_idx_size:
        raise ValueError(f"Manifest size mismatch: got {len(idx_raw)}, expected {expected_idx_size}")

    table_bytes = idx_raw[64:]
    got_table_crc = crc32c(table_bytes) if num_bricks > 0 else 0
    if got_table_crc != table_crc:
        raise ValueError(
            f"Manifest table CRC32C mismatch: got 0x{got_table_crc:08x}, expected 0x{table_crc:08x}"
        )

    actual_cold_size = cold_path.stat().st_size
    if actual_cold_size != cold_file_bytes:
        raise ValueError(
            f"Cold file size mismatch: got {actual_cold_size}, manifest expects {cold_file_bytes}"
        )

    verified = 0
    with cold_path.open("rb") as f_cold:
        for i in range(num_bricks):
            rec = struct.unpack_from(BRICK_FMT, table_bytes, i * 64)
            (
                file_off,
                aligned_4k,
                gate_off,
                up_off,
                down_off,
                gate_b,
                up_b,
                down_b,
                payload_b,
                want_crc,
                layer,
                expert_id,
                _qfmt,
                flags,
                _res,
            ) = rec

            if (flags & COLD_BRICK_FLAG_VALID) == 0:
                continue
            if (file_off % COLD_ALIGN_4K) != 0 or (aligned_4k % COLD_ALIGN_4K) != 0:
                raise ValueError(f"Brick (L{layer}, E{expert_id}) violates 4 KiB alignment")
            if aligned_4k > max_brick_4k:
                raise ValueError(f"Brick (L{layer}, E{expert_id}) exceeds max_brick_bytes_4k")
            if gate_off + gate_b > up_off or up_off + up_b > down_off or down_off + down_b > payload_b:
                raise ValueError(f"Brick (L{layer}, E{expert_id}) tensor offsets overlap")
            if payload_b > aligned_4k:
                raise ValueError(f"Brick (L{layer}, E{expert_id}) payload exceeds aligned_4k")

            f_cold.seek(file_off)
            blob = f_cold.read(aligned_4k)
            if len(blob) != aligned_4k:
                raise ValueError(f"Truncated read for brick (L{layer}, E{expert_id})")
            got_crc = crc32c(blob)
            if got_crc != want_crc:
                raise ValueError(
                    f"CRC32C mismatch on (L{layer}, E{expert_id}): "
                    f"got 0x{got_crc:08x}, want 0x{want_crc:08x}"
                )
            verified += 1

    return verified, actual_cold_size


def iter_synthetic_bricks(args: argparse.Namespace) -> Iterable[Tuple[int, int, bytes, bytes, bytes]]:
    rng = random.Random(args.seed)
    if args.gate_bytes is not None:
        gate_sz = args.gate_bytes
        up_sz = args.up_bytes if args.up_bytes is not None else gate_sz
        down_sz = args.down_bytes if args.down_bytes is not None else gate_sz
    else:
        gate_sz = estimate_quant_matrix_bytes(args.quant_format, args.ffn_dim, args.hidden_dim)
        up_sz = estimate_quant_matrix_bytes(args.quant_format, args.ffn_dim, args.hidden_dim)
        down_sz = estimate_quant_matrix_bytes(args.quant_format, args.hidden_dim, args.ffn_dim)

    if args.cold_experts is not None:
        cold_count = min(args.experts, max(1, args.cold_experts))
    else:
        cold_count = min(args.experts, max(1, int(round(args.experts * args.cold_fraction))))

    # Cold-tail experts occupy the highest expert indices [experts - cold_count, experts).
    cold_start = args.experts - cold_count
    for layer in range(args.layers):
        for eid in range(cold_start, args.experts):
            yield (
                layer,
                eid,
                _rand_bytes(rng, gate_sz),
                _rand_bytes(rng, up_sz),
                _rand_bytes(rng, down_sz),
            )


def iter_directory_bricks(input_dir: Path) -> Iterable[Tuple[int, int, bytes, bytes, bytes]]:
    pattern = re.compile(r"^L(\d+)_E(\d+)_(gate|up|down)\.(bin|npy)$", re.IGNORECASE)
    grouped: Dict[Tuple[int, int], Dict[str, Path]] = {}

    for entry in sorted(input_dir.iterdir()):
        if not entry.is_file():
            continue
        m = pattern.match(entry.name)
        if not m:
            continue
        layer = int(m.group(1))
        eid = int(m.group(2))
        role = m.group(3).lower()
        grouped.setdefault((layer, eid), {})[role] = entry

    if not grouped:
        raise ValueError(
            f"No L<layer>_E<expert>_{{gate,up,down}}.{{bin,npy}} files found in {input_dir}"
        )

    for (layer, eid) in sorted(grouped.keys()):
        parts = grouped[(layer, eid)]
        for role in ("gate", "up", "down"):
            if role not in parts:
                raise ValueError(f"Missing '{role}' tensor for (L{layer}, E{eid}) in {input_dir}")
        yield (
            layer,
            eid,
            read_tensor_payload(parts["gate"]),
            read_tensor_payload(parts["up"]),
            read_tensor_payload(parts["down"]),
        )


def iter_spec_bricks(spec_path: Path) -> Iterable[Tuple[int, int, bytes, bytes, bytes]]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    entries = spec["bricks"] if isinstance(spec, dict) else spec
    base_dir = spec_path.parent

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (base_dir / p)

    sorted_entries = sorted(entries, key=lambda e: (int(e["layer"]), int(e["expert_id"])))
    for item in sorted_entries:
        layer = int(item["layer"])
        eid = int(item["expert_id"])
        gate = read_tensor_payload(
            _resolve(item["gate_path"]), item.get("gate_offset"), item.get("gate_size")
        )
        up = read_tensor_payload(
            _resolve(item["up_path"]), item.get("up_offset"), item.get("up_size")
        )
        down = read_tensor_payload(
            _resolve(item["down_path"]), item.get("down_offset"), item.get("down_size")
        )
        yield (layer, eid, gate, up, down)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pack synthetic or real MoE [gate|up|down] tensors into 4 KiB-aligned .kettle.cold bricks."
    )
    ap.add_argument(
        "--mode",
        choices=("synthetic", "directory", "spec", "verify"),
        default="synthetic",
        help="Pack synthetic tensors, pack real tensors from directory/spec JSON, or verify a bundle.",
    )
    ap.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output base path or .kettle.cold path (for --mode verify, path to existing .kettle.cold).",
    )
    ap.add_argument("--layers", type=int, default=4, help="Number of MoE layers (synthetic mode).")
    ap.add_argument("--experts", type=int, default=128, help="Total experts per layer.")
    ap.add_argument(
        "--cold-fraction",
        type=float,
        default=0.20,
        help="Cold-tail expert fraction per layer when --cold-experts is omitted (default: 0.20).",
    )
    ap.add_argument(
        "--cold-experts",
        type=int,
        default=None,
        help="Explicit number of cold-tail experts per layer (overrides --cold-fraction).",
    )
    ap.add_argument("--hidden-dim", type=int, default=2688, help="Model hidden dim (synthetic mode).")
    ap.add_argument("--ffn-dim", type=int, default=1856, help="Expert FFN intermediate dim (synthetic mode).")
    ap.add_argument("--gate-bytes", type=int, default=None, help="Override gate tensor byte size.")
    ap.add_argument("--up-bytes", type=int, default=None, help="Override up tensor byte size.")
    ap.add_argument("--down-bytes", type=int, default=None, help="Override down tensor byte size.")
    ap.add_argument(
        "--quant-format",
        choices=tuple(QUANT_FORMATS.keys()),
        default="r4k4_kq2_128s",
        help="Quantization format tag (and synthetic size estimator).",
    )
    ap.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed (synthetic mode).")
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory of L<layer>_E<expert>_{gate,up,down}.{bin,npy} files (--mode directory).",
    )
    ap.add_argument(
        "--spec-json",
        type=Path,
        default=None,
        help="JSON spec file listing real [gate|up|down] tensor paths/slices (--mode spec).",
    )
    ap.add_argument(
        "--self-verify",
        action="store_true",
        help="Read back and verify all brick CRC32Cs immediately after packing.",
    )
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cold_path, idx_path, json_path = derive_output_paths(args.output)

    if args.mode == "verify":
        count, total_bytes = verify_cold_bundle(cold_path, idx_path)
        print(
            f"[OK] Verified {count} cold bricks ({total_bytes / (1024 * 1024):.2f} MiB) "
            f"in {cold_path} + {idx_path}"
        )
        return 0

    qfmt_id = QUANT_FORMATS[args.quant_format]
    if args.mode == "synthetic":
        bricks = iter_synthetic_bricks(args)
    elif args.mode == "directory":
        if args.input_dir is None:
            ap.error("--input-dir is required for --mode directory")
        bricks = iter_directory_bricks(args.input_dir)
    elif args.mode == "spec":
        if args.spec_json is None:
            ap.error("--spec-json is required for --mode spec")
        bricks = iter_spec_bricks(args.spec_json)
    else:
        ap.error(f"Unsupported mode: {args.mode}")

    manifest = write_cold_bundle(
        cold_path=cold_path,
        idx_path=idx_path,
        json_path=json_path,
        num_layers=args.layers,
        num_experts_per_layer=args.experts,
        quant_format=qfmt_id,
        brick_items=bricks,
    )

    print(
        f"[PACKED] {manifest['num_cold_bricks']} cold bricks -> {cold_path} "
        f"({manifest['cold_file_bytes'] / (1024 * 1024):.2f} MiB, "
        f"max_brick={manifest['max_brick_bytes_4k'] // 1024} KiB, "
        f"slot_stride=0x{manifest['recommended_slot_stride_bytes']:x}, "
        f"bounce_arena={manifest['recommended_bounce_arena_bytes'] // (1024 * 1024)} MiB)"
    )
    print(f"         binary idx: {idx_path} (table_crc32c={manifest['table_crc32c']})")
    print(f"         json meta:  {json_path}")

    if args.self_verify:
        count, _ = verify_cold_bundle(cold_path, idx_path)
        print(f"[VERIFIED] {count}/{manifest['num_cold_bricks']} bricks byte-exact CRC32C match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
