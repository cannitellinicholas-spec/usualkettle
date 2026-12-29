# M06 CPU service profile

Build [the engine](../engine/README.md) natively for each CPU. Keep the executable and its complete shared library directory together. Verify the paths of the mapped libraries after restart, since a build directory can appear in the executable's RUNPATH.

Both configurations retain one sequence, 32,768 context positions, CPU-only weights, flash attention, Q4 KV and zero polling. The six decode workers and seven batch workers use distinct physical cores within the service CPU mask. The guarded KQ2 head widens the first pass to 1,024 and uses a fallback margin of four. It can still change distribution tails. A faster narrow shortlist previously discarded a winning token.

```sh
export KETTLE_TWOSTAGE_HEAD=1 KETTLE_TWOSTAGE_HEAD_STATS=1
export KETTLE_TWOSTAGE_HEAD_HOT_ROWS=32768 KETTLE_TWOSTAGE_HEAD_MODE=kq2
export KETTLE_TWOSTAGE_HEAD_FIRST=1024 KETTLE_TWOSTAGE_HEAD_MAX_ROWS=4096
export KETTLE_TWOSTAGE_HEAD_CLAMP=1 KETTLE_TWOSTAGE_HEAD_Z=6 KETTLE_TWOSTAGE_HEAD_MARGIN=4
export KETTLE_MMID_PAD2=1 KETTLE_MMID_BLOCK2=1
export LLAMA_ARG_LOAD_MODE=none
unset KETTLE_UK126_MAP KETTLE_UK126_E8 KETTLE_KQ3S_WHT KETTLE_FORCE_AVX2 KETTLE_SQ_PACER
unset KETTLE_Q3K_PREFETCH KETTLE_UK062_BP
```

Shared arguments for llama-server

```text
-ngl 0 -np 1 -c 32768 -t 6 -tb 7 -fa on --cache-type-k q4_0 --cache-type-v q4_0 --poll 0 --jinja
```

| CPU and model | Extra environment | Additional arguments |
|---|---|---|
| i9-13900KF, refitted KQ3S_64 with draft head | KETTLE_UK062_BP=1 | `--spec-type draft-mtp --spec-draft-n-max 3 --no-spec-draft-mtp-adaptive --spec-draft-type-k f16 --spec-draft-type-v f16 --spec-draft-ngl 0` |
| i9-10900, Q3_K_M | KETTLE_Q3K_PREFETCH=1 | `--spec-type kettle-sam --spec-kettle-sam-n-max 8 --spec-kettle-sam-adaptive --spec-kettle-sam-snap-mod4` |

## Installation checks

Each service passed a 16-token Python reply and a 19-token JSON reply. The edit prompt explicitly listed the text to preserve. The two checks pooled 33 decode intervals over the reported decode time, giving 25.94 tok/s on the 13900KF and 18.14 tok/s on the 10900. Both services kept zero swap. Long-context performance, task-level accuracy and concurrent GPU throughput remain unmeasured for this combination. Keep these short checks separate from the [earlier controlled runs](../engine/quality/RESULTS.md).

For exact parameter-only edits use [the local command or the response validator](PARAMETER-RENAME.md). The unrestricted chat endpoint does not enforce a source-code contract.
