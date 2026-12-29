#!/usr/bin/env bash
set -euo pipefail
exe="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
tmp="$(mktemp -d)"
trap 'rm -fr "$tmp"' EXIT
cd "$tmp"
unset KETTLE_FORCE_AVX2 KETTLE_SQ_PACER KETTLE_UK126_MAP KETTLE_UK126_E8 KETTLE_KQ3S_WHT
for variant in 0 1; do
    export EXPECT_BP=$variant KETTLE_UK062_BP=$variant
    for mode in pure normal; do
        for shape in small up down; do
            if [[ "$variant" == 0 && "$shape" != small ]];then continue;fi
            nice -n 15 "$exe" "$mode" "$shape"
        done
    done
done
EXPECT_BP=0 KETTLE_FORCE_AVX2=1 nice -n 15 "$exe" pure small
EXPECT_BP=0 KETTLE_SQ_PACER=1 nice -n 15 "$exe" pure small
EXPECT_BP=0 KETTLE_UK062_BP=invalid nice -n 15 "$exe" pure small
for mode in only_cold all; do nice -n 15 "$exe" "$mode" small;done
