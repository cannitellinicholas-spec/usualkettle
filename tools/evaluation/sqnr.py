"""UK-023. Recompute reconstruction SQNR from tensor-level energy receipts."""
import argparse
import json
import math
from pathlib import Path


def aggregate(text):
    tensors = {}
    for line in text.splitlines():
        if not line.startswith("SQNR "):
            continue
        _, name, *parts = line.split()
        if name in tensors:
            raise ValueError("repeated tensor")
        fields = dict(item.split('=', 1) for item in parts)
        if len(fields) != len(parts):
            raise ValueError("duplicate field")
        count = int(fields['weights'])
        signal, noise = float(fields['signal']), float(fields['noise'])
        if count <= 0 or not all(math.isfinite(x) and x >= 0 for x in (signal, noise)):
            raise ValueError("invalid tensor energies")
        tensors[name] = (count, signal, noise)
    if not tensors:
        raise ValueError("missing per-tensor evidence")
    total, signal, noise = zip(*tensors.values())
    s, n = math.fsum(signal), math.fsum(noise)
    if not (s and n):
        raise ValueError("finite SQNR requires nonzero signal and noise")
    return dict(tensors=len(total), weights=sum(total), signal=s, noise=n,
                sqnr_db=10 * (math.log10(s) - math.log10(n)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(aggregate(args.receipt.read_text()), indent=2))
    except (KeyError, OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
