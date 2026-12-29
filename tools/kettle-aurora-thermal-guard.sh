#!/usr/bin/env bash
# Retired compatibility entry point. Do not operate fans or stop other jobs.
# A nonzero exit prevents callers treating this as active protection.
set -eu
printf '%s\n' 'No watchdog started. The legacy fan-control script is retired.' \
  'Use the strict local CPU router guard and an independent host monitor.' >&2
exit 2
