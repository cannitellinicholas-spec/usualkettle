# M06 compact draft with accelerated target

Build from the engine/quality directory. This is a standalone CPU test on a matching KAT MTP GGUF. Use an isolated model window with the same host and affinity as the control. The input contains eight synthetic coding prompts.

```sh
export LD_LIBRARY_PATH="$LIB"
export KETTLE_TWOSTAGE_HEAD=1 KETTLE_TWOSTAGE_HEAD_HOT_ROWS=32768 KETTLE_TWOSTAGE_HEAD_STATS=1
export KETTLE_UK062_BP=1 KETTLE_MMID_PAD2=1 KETTLE_MMID_BLOCK2=1
unset KETTLE_UK126_MAP KETTLE_UK126_E8 KETTLE_KQ3S_WHT KETTLE_FORCE_AVX2 KETTLE_SQ_PACER
bash live/blend/build.sh "$M06_SRC" "$LD_LIBRARY_PATH"
modes=mtp,d32,adaptive32,utility,utility,adaptive32,d32,mtp
taskset -c "$CORES" live/blend/blend_probe "$MTP_MODEL" cases.tsv blend.jsonl "$modes" >blend.log 2>&1
python3 -B live/blend/audit.py blend.jsonl "$modes"
```

The optional `--r10` parameter additionally compares generated tokens against the earlier six-thread control. The main comparison always uses the first stock arm in the current process. The control and modified arms use the same callback, 48-token limit, MTP maximum of three, six decode and seven batch threads, Q4_0 target KV and F16 draft KV. Inputs and model loading are outside decode timing. The first stock arm may pay a one-time head build. Retain both orderings and report prefill-inclusive and decode-only rates.

* The stock arm uses the accelerated target and shared full draft head.
* The compact arms use the same accelerated target. Only the draft's output multiplication receives the private 32,768-row Q6_K shortlist. The hook expands the result back to full vocabulary order before backend sampling. Adaptive32 also enables the engine's adaptive draft policy.
* The utility arm uses full MTP logits. Calibration and later measured cuts are counted separately. The cost of computing probabilities and any discarded draft tokens is included.

The draft code requires complete projection callbacks and validates sampled token membership. The offline validator additionally requires the exact number of native head evaluations, nonzero R8 grouped routes, a complete case grid and the same profile across arms. Scores use the bounded checker in `live/check.py`. A repeated answer on this sample does not prove general quality parity. The two-stage head can alter distributions despite stable greedy choices.
