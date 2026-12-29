#!/usr/bin/env python3
"""Read-only GGUF auditor for UK-047.

Reports every tensor whose name contains ssm_alpha or ssm_beta and fails if any
of those tensors is not F32 (GGML type 0). Also fails on missing alpha/beta
pairs, duplicate gates for the same layer, and unexpected gate names. Does not
rewrite the file.

Expected KAT-Coder gate names are blk.<layer>.ssm_alpha.weight and
blk.<layer>.ssm_beta.weight. A complete recipe is 30 GDN layers, 60 gates.

GGML type 144 is UsualKettle KQ3S_64. This checks the tensor directory only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_KQ3S_64 = 144
GATE_NAME_RE = re.compile(r"^blk\.([0-9]{1,8})\.(ssm_alpha|ssm_beta)\.weight$")

# GGUF metadata value types
(
    GGUF_UINT8,
    GGUF_INT8,
    GGUF_UINT16,
    GGUF_INT16,
    GGUF_UINT32,
    GGUF_INT32,
    GGUF_FLOAT32,
    GGUF_BOOL,
    GGUF_STRING,
    GGUF_ARRAY,
    GGUF_UINT64,
    GGUF_INT64,
    GGUF_FLOAT64,
) = range(13)

TYPE_NAME = {
    0: "F32",
    1: "F16",
    8: "Q8_0",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    30: "BF16",
    144: "KQ3S_64",
}


class GgufError(RuntimeError):
    pass


class Reader:
    """Bounded directory reads. A model can exceed available system RAM."""

    def __init__(self, src: BinaryIO):
        self.src = src
        self.limit = min(os.fstat(src.fileno()).st_size, 1 << 30)

    def need(self, size: int) -> None:
        if self.src.tell() + size > self.limit:
            raise GgufError("truncated GGUF or directory exceeds 1 GiB")

    def skip(self, size: int) -> None:
        self.need(size)
        self.src.seek(size, os.SEEK_CUR)

    def raw(self, size: int) -> bytes:
        self.need(size)
        data = self.src.read(size)
        if len(data) != size:
            raise GgufError("short GGUF directory read")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 4096:
            raise GgufError("excessive GGUF key or tensor name length")
        return self.raw(n).decode("utf-8")


WIDTHS = {
    GGUF_UINT8: 1, GGUF_INT8: 1, GGUF_BOOL: 1,
    GGUF_UINT16: 2, GGUF_INT16: 2, GGUF_UINT32: 4,
    GGUF_INT32: 4, GGUF_FLOAT32: 4, GGUF_UINT64: 8,
    GGUF_INT64: 8, GGUF_FLOAT64: 8,
}


def skip_value(r: Reader, vt: int) -> None:
    count = 1
    if vt == GGUF_ARRAY:
        vt, count = r.u32(), r.u64()
    if vt in WIDTHS:
        r.skip(count * WIDTHS[vt])
    elif vt == GGUF_STRING:
        if count > 4_000_000:
            raise GgufError("excessive string array length")
        for _ in range(count):
            r.skip(r.u64())
    else:
        raise GgufError(f"unsupported GGUF value type {vt}")


def parse_gguf(path: Path) -> dict:
    with path.open("rb") as src:
        return parse_directory(Reader(src), path)


def parse_directory(r: Reader, path: Path) -> dict:
    magic = r.raw(4)
    if magic != GGUF_MAGIC:
        raise GgufError(f"{path}: not a GGUF file (magic={magic!r})")
    version = r.u32()
    if version not in (2, 3):
        raise GgufError(f"{path}: unsupported GGUF version {version}")
    n_tensors = r.u64()
    n_kv = r.u64()
    if n_tensors > 1_000_000 or n_kv > 1_000_000:
        raise GgufError("excessive tensor or metadata count")
    for _ in range(n_kv):
        r.string()
        skip_value(r, r.u32())
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        n_dims = r.u32()
        if not 1 <= n_dims <= 4:
            raise GgufError("invalid GGUF dimensions")
        dims = [r.u64() for _ in range(n_dims)]
        ttype = r.u32()
        offset = r.u64()
        if "ssm_alpha" not in name and "ssm_beta" not in name:
            continue
        if len(tensors) >= 8192:
            raise GgufError("excessive gate count")
        tensors.append(
            {
                "name": name,
                "n_dims": n_dims,
                "dims": dims,
                "type": ttype,
                "type_name": TYPE_NAME.get(ttype, f"TYPE_{ttype}"),
                "offset": offset,
            }
        )
    return {
        "path": str(path),
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "tensors": tensors,
    }


def _gate_brief(t: dict) -> dict:
    return {
        "name": t["name"],
        "type": t["type"],
        "type_name": t["type_name"],
        "dims": t["dims"],
    }


def classify_gates(gates: list[dict]) -> dict:
    unexpected = []
    duplicates = []
    seen: dict[tuple[int, str], dict] = {}
    for t in gates:
        match = GATE_NAME_RE.fullmatch(t["name"])
        if not match:
            unexpected.append(_gate_brief(t))
            continue
        layer = int(match.group(1))
        kind = match.group(2)
        key = (layer, kind)
        if key in seen:
            duplicates.append(
                {
                    "name": t["name"],
                    "layer": layer,
                    "kind": kind,
                    "type_name": t["type_name"],
                }
            )
            continue
        seen[key] = t

    missing_pairs = []
    layers = sorted({layer for layer, _kind in seen})
    for layer in layers:
        if (layer, "ssm_alpha") not in seen:
            missing_pairs.append({"layer": layer, "missing": "ssm_alpha"})
        if (layer, "ssm_beta") not in seen:
            missing_pairs.append({"layer": layer, "missing": "ssm_beta"})

    alpha_layers = sorted(layer for layer, kind in seen if kind == "ssm_alpha")
    beta_layers = sorted(layer for layer, kind in seen if kind == "ssm_beta")
    complete_pairs = sorted(set(alpha_layers) & set(beta_layers))
    return {
        "unexpected_gates": unexpected,
        "duplicate_gates": duplicates,
        "missing_pairs": missing_pairs,
        "ssm_alpha_count": sum(1 for t in gates if "ssm_alpha" in t["name"]),
        "ssm_beta_count": sum(1 for t in gates if "ssm_beta" in t["name"]),
        "unique_ssm_alpha": len(alpha_layers),
        "unique_ssm_beta": len(beta_layers),
        "complete_pair_count": len(complete_pairs),
        "layers": layers,
    }


def audit(path: Path) -> dict:
    parsed = parse_gguf(path)
    gates = [
        t
        for t in parsed["tensors"]
        if "ssm_alpha" in t["name"] or "ssm_beta" in t["name"]
    ]
    counts = Counter(t["type_name"] for t in gates)
    bad = [t for t in gates if t["type"] != GGML_TYPE_F32]
    classified = classify_gates(gates)
    pair_ok = (
        not classified["missing_pairs"]
        and not classified["duplicate_gates"]
        and not classified["unexpected_gates"]
        and classified["unique_ssm_alpha"] == classified["unique_ssm_beta"]
    )
    return {
        "path": str(path),
        "gguf_version": parsed["version"],
        "n_tensors": parsed["n_tensors"],
        "ssm_gate_count": len(gates),
        "ssm_gate_types": dict(counts),
        "ssm_alpha_count": classified["ssm_alpha_count"],
        "ssm_beta_count": classified["ssm_beta_count"],
        "unique_ssm_alpha": classified["unique_ssm_alpha"],
        "unique_ssm_beta": classified["unique_ssm_beta"],
        "complete_pair_count": classified["complete_pair_count"],
        "non_f32": [_gate_brief(t) for t in bad],
        "missing_pairs": classified["missing_pairs"],
        "duplicate_gates": classified["duplicate_gates"],
        "unexpected_gates": classified["unexpected_gates"],
        "ok": len(gates) > 0 and not bad and pair_ok,
        "missing_gates": len(gates) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Audit GGUF ssm_alpha/ssm_beta tensor types (UK-047)")
    p.add_argument("gguf", nargs="+", type=Path)
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--expect-gates",
        type=int,
        default=None,
        help="optional expected ssm_alpha+ssm_beta count (KAT-Coder is 60)",
    )
    args = p.parse_args(argv)
    reports = []
    rc = 0
    for path in args.gguf:
        try:
            rep = audit(path)
        except (OSError, UnicodeError, GgufError) as e:
            print(f"ERROR {path}: {e}", file=sys.stderr)
            rc = 1
            continue
        if args.expect_gates is not None and rep["ssm_gate_count"] != args.expect_gates:
            rep["ok"] = False
            rep["count_mismatch"] = {
                "expected": args.expect_gates,
                "got": rep["ssm_gate_count"],
            }
        if args.expect_gates is not None and args.expect_gates % 2 == 0:
            expect_pairs = args.expect_gates // 2
            if (
                rep["unique_ssm_alpha"] != expect_pairs
                or rep["unique_ssm_beta"] != expect_pairs
                or rep["complete_pair_count"] != expect_pairs
            ):
                rep["ok"] = False
                rep["pair_mismatch"] = {
                    "expected_pairs": expect_pairs,
                    "unique_ssm_alpha": rep["unique_ssm_alpha"],
                    "unique_ssm_beta": rep["unique_ssm_beta"],
                    "complete_pair_count": rep["complete_pair_count"],
                }
        reports.append(rep)
        if not rep["ok"]:
            rc = 2
        if not args.json:
            status = "PASS" if rep["ok"] else "FAIL"
            print(
                f"{status} {path}: gates={rep['ssm_gate_count']} "
                f"alpha={rep['ssm_alpha_count']} beta={rep['ssm_beta_count']} "
                f"pairs={rep['complete_pair_count']} types={rep['ssm_gate_types']}"
            )
            for t in rep["non_f32"]:
                print(f"  quantized gate: {t['name']} {t['type_name']} dims={t['dims']}")
            for item in rep["missing_pairs"]:
                print(f"  missing pair: layer {item['layer']} missing {item['missing']}")
            for item in rep["duplicate_gates"]:
                print(
                    f"  duplicate gate: {item['name']} layer {item['layer']} {item['kind']}"
                )
            for item in rep["unexpected_gates"]:
                print(f"  unexpected gate name: {item['name']} {item['type_name']}")
            if rep.get("count_mismatch"):
                print(
                    f"  gate count {rep['count_mismatch']['got']} != expected {rep['count_mismatch']['expected']}"
                )
            if rep.get("pair_mismatch"):
                pm = rep["pair_mismatch"]
                print(
                    "  pair count "
                    f"alpha={pm['unique_ssm_alpha']} beta={pm['unique_ssm_beta']} "
                    f"complete={pm['complete_pair_count']} != expected {pm['expected_pairs']}"
                )
            if rep["missing_gates"]:
                print("  no ssm_alpha/ssm_beta tensors found")
    if args.json:
        json.dump(reports if len(reports) != 1 else reports[0], sys.stdout, indent=2)
        sys.stdout.write("\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
