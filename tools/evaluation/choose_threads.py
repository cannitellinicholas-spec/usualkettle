"""UK-210. Recommend threads only for the exact offline CPU sweep supplied."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def recommend(report):
    rows = report["rows"]
    cores = report["cores"]
    if len(cores) != 6 or len(set(map(int, cores))) != 6 or not report["model"]:
        raise ValueError("bad CPU set or model")
    if len(rows) != 12:
        raise ValueError("six complete pairs required")
    phases = {"pp": 128, "tg": 32}
    rates = {phase: {4: [], 6: []} for phase in phases}
    for i, row in enumerate(rows):
        pair = i // 2
        expected = (4, 6)[(pair + i) % 2]
        if row["pair"] != pair or row["threads"] != expected:
            raise ValueError("unmatched or reordered pair")
        for phase, tokens in phases.items():
            times = row[phase + "_ns"]
            if len(times) != 3 or any(type(t) is not int or t <= 0 for t in times):
                raise ValueError("missing or invalid duration")
            rate = mean(tokens * 1e9 / t for t in times)
            if not math.isclose(rate, row[phase], rel_tol=0.00001):
                raise ValueError("throughput disagrees with raw timings")
            rates[phase][expected].append(rate)
    result = dict(model=report["model"], scope="isolated_cpu_only",
                  suggested_threads=4, cores=cores[:4], phases={})
    for phase, samples in rates.items():
        result["phases"][phase] = {
            "four": median(samples[4]), "six": median(samples[6]),
            "wins": sum(a < b for a, b in zip(samples[4], samples[6])),
            "gain_pct": 100 * (median(samples[6]) / median(samples[4]) - 1),
        }
    # No claim for a different model or under a concurrent GPU workload.
    if all(p["wins"] == 6 and p["gain_pct"] > 0 for p in result["phases"].values()):
        result.update(suggested_threads=6, cores=cores)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    print(json.dumps(recommend(json.loads(parser.parse_args().sweep.read_text())), indent=2))
