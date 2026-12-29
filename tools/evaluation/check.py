#!/usr/bin/env python3
"""Exercise only checked-in offline fixtures. Never start an inference request."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / 'tests/evaluation'
SUITES = ('test_score_4arm_v2.py', 'test_kettle_cli_hardening.py',
          'test_trueline_hardening.py', 'test_gates.py', 'coding_suite_v2/run_coding_suite_v2.py')


def main():
    failed = []
    for path in SUITES:
        try:
            subprocess.run([sys.executable, '-I', '-B', str(TESTS / path)],
                           cwd=ROOT, check=True, timeout=60)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            failed.append(path)
    print(f'{len(SUITES) - len(failed)}/{len(SUITES)} offline suites passed')
    if failed:
        print('Failed', *failed, file=sys.stderr)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
