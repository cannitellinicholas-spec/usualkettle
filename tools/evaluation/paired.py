#!/usr/bin/env python3
"""Offline UK-243/246 analyzer for run_gpu_dip_v2 receipts. No endpoint access."""
import argparse
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path

MIN_PAIRS = 15
LIMIT = 1.7


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


@lru_cache(maxsize=128)
def t95(df):
    """One-sided Student t quantile. Simpson integration on [0, t]."""
    if type(df) is not int or df < 2:
        raise ValueError("at least three pairs for a confidence bound")
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def density(x):
        return (1 + x * x / df) ** (-(df + 1) / 2)

    left, right = 0.0, 4.0
    for _ in range(48):
        x = (left + right) / 2
        h = x / 400
        total = 1 + density(x) + math.fsum(
            (4 if i % 2 else 2) * density(i * h) for i in range(1, 400)
        )
        if 0.5 + c * h * total / 3 < 0.95:
            left = x
        else:
            right = x
    return right


def summarize_dips(dips):
    if not all(number(x) and x < 100 for x in dips):
        raise ValueError("invalid throughput dip")
    n = len(dips)
    mean = statistics.fmean(dips) if n else None
    sd = statistics.stdev(dips) if n > 1 else None
    upper = lower = None
    verdict = "INCONCLUSIVE"
    if n >= 3:
        half = t95(n - 1) * sd / math.sqrt(n)
        lower, upper = mean - half, mean + half
        if n >= MIN_PAIRS:
            if upper < LIMIT:
                verdict = "PASS"
            elif lower > LIMIT:
                verdict = "FAIL"
    return dict(n=n, mean=mean, sd=sd, upper95=upper, lower95=lower, verdict=verdict)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rate(r, concurrent, slots):
    """Recompute wall-clock throughput from individual completions."""
    require(r['clean'] is True and r['reject_reasons'] == [], 'unclean round')
    require(r['kettle_active'] is concurrent, 'wrong arm')
    require(type(r['n_gpu_slots']) is int and r['n_gpu_slots'] == slots, 'slot count changed')
    require(r['all_slots_overlap'] is True, 'no simultaneous GPU activity')
    keys = r['slot_tid_keys']
    require(len(keys) == r['n_distinct_slot_tid_intervals'] == slots
            and all(type(x) is int and x >= 0 for k in keys for x in k)
            and len({s for s, _ in keys}) == slots
            and len({t for _, t in keys}) == slots, 'invalid GPU task identities')
    for name, limit in [('submit_skew_ms', 50), ('max_poll_gap_ms', 250)]:
        require(number(r[name]) and 0 <= r[name] <= limit, 'invalid ' + name)
    require(r['kettle_thr_leaked'] is False, 'worker still alive')
    busy, polls = map(int, r['kettle_busy_samples'].split('/'))
    require(0 <= busy <= polls and polls >= 2, 'invalid CPU samples')
    if concurrent:
        require(busy / polls >= .95, 'CPU active on fewer than 95% of polls')
        require(r['kettle_drained'] is True and r['kettle_stats']
                and all(k['ok'] is True and type(k['predicted_n']) is int
                        and k['predicted_n'] > 0 for k in r['kettle_stats']), 'CPU request failed')
    else:
        require(busy == 0 and r['kettle_stats'] == [], 'CPU active in solo round')
    reqs = r['reqs']
    require(len(reqs) == slots and len({q['req'] for q in reqs}) == slots, 'incomplete GPU set')
    wall = r['shared_wall_s']
    require(number(wall) and wall > 0, 'invalid wall time')
    profile = set()
    for q in reqs:
        require(q['usage_present'] is True and q['finish_reason'] == 'length', 'missing completion')
        require(all(type(q[k]) is int and q[k] > 0 for k in ('prompt_tokens','completion_tokens')),
                'invalid token count')
        require(all(type(q[k]) is int and q[k] >= 0 for k in ('content_len','reasoning_len'))
                and q['content_len'] + q['reasoning_len'] > 0, 'empty completion')
        require(number(q['wall_s']) and 0 < q['wall_s'] <= wall + .000001, 'invalid request time')
        profile.add((q['prompt_tokens'], q['completion_tokens']))
    require(len(profile) == 1, 'varied workload')
    settings = profile.pop()
    total = slots * settings[1]
    require(total == r['total_output_tokens'], 'wrong total')
    value = total / wall
    require(number(value) and number(r['agg_tps']) and math.isclose(r['agg_tps'], value, rel_tol=1e-6),
            'reported throughput differs from counts')
    return settings, value


def analyze(data):
    """Legacy receipts support a timing estimate only. Never grant deployment."""
    require(isinstance(data, dict) and not data.get('in_progress'), 'incomplete receipt')
    slots = data['n_gpu_slots']
    require(type(slots) is int and slots > 0, 'missing slot count')
    rounds = data['rounds']
    require(isinstance(rounds, list) and len(rounds) % 2 == 0, 'unpaired round')
    planned = len(rounds) // 2
    order = [f'{arm}{i}' for i in range(1, planned + 1) for arm in ('SC' if i % 2 else 'CS')]
    require(data['order'] == order == [r['round'] for r in rounds], 'unexpected pair sequence')
    profile, _ = rate(data['warmup'], False, slots)
    dips, rejected = [], []
    for index in range(0, len(rounds), 2):
        by_arm = {}
        try:
            for r in rounds[index:index + 2]:
                arm = r['round'][0]
                params, by_arm[arm] = rate(r, arm == 'C', slots)
                require(profile == params, 'workload differs from warmup')
            dips.append(100.0 * (1.0 - by_arm['C'] / by_arm['S']))
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            rejected.append(dict(pair=index // 2 + 1, cause=str(exc)))
    stats = summarize_dips(dips)
    return dict(slots=slots, planned_pairs=planned, rejected=rejected, dip_pct=dips,
                statistics=stats, timing_verdict='INCONCLUSIVE' if rejected else stats['verdict'],
                # Counts of positive polls cannot establish duration overlap, correctness
                # or an exclusive reservation. Never present them as a release gate.
                deployment_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    try:
        report = analyze(json.loads(args.receipt.read_text()))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (TypeError, KeyError, ValueError, OSError, OverflowError, AttributeError) as exc:
        parser.error(str(exc))
    return 0 if report['timing_verdict'] == 'PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
