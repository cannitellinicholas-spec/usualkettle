#!/usr/bin/env python3
"""UK-047. Compare saved request bodies and outputs without contacting model servers."""
import argparse
import json
from pathlib import Path

CASES = {'coding_merge_intervals', 'tool_calculator'}
SAMPLING = {'temperature': 0, 'top_k': 1, 'seed': 42}


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def extracts(side):
    if not isinstance(side, dict) or set(side) != CASES:
        raise ValueError("both cases are required")
    out = {}
    for name, record in side.items():
        body = record['request']
        if not isinstance(body, dict) or not body.get('messages') or not isinstance(body['messages'], list):
            raise ValueError("original request messages required")
        if type(body.get('max_tokens')) is not int or body['max_tokens'] <= 0:
            raise ValueError("missing token budget")
        for key, expected in SAMPLING.items():
            if type(body.get(key)) not in (int, float) or body[key] != expected:
                raise ValueError(f"wrong or missing {key}")
        choices = record['response']['choices']
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("one response choice required")
        text = choices[0]['message'].get('reasoning_content')
        if not isinstance(text, str) or not text.strip():
            raise ValueError("missing reasoning sample")
        out[name] = dict(
            request=canonical({k: v for k, v in body.items() if k != 'model'}),
            occurrences=text.count('\u00f2'), characters=len(text),
            finish=choices[0].get('finish_reason')
        )
    return out


def compare(data):
    if set(data) != {'original', 'candidate'}:
        raise ValueError("both arms required")
    left, right = (extracts(data[name]) for name in ('original', 'candidate'))
    results = {}
    for case in sorted(CASES):
        if left[case].pop('request') != right[case].pop('request'):
            raise ValueError(f"unmatched request for {case}")
        results[case] = {'original': left[case], 'candidate': right[case]}
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(json.loads(args.records.read_text())), indent=2))
    except (KeyError, ValueError, OSError, AttributeError, TypeError) as exc:
        parser.error(str(exc))
