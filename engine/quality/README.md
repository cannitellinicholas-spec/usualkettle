# CPU completion benchmark

[See the measured CPU rates, checks and limitations](RESULTS.md).

This test compares the release runtime with the experimental runtime on the same host and model file. It covers greedy decoding, Kettle SAM, MTP when present and an n-gram alternative. Use a dedicated, idle CPU window. The harness starts no servers. Keep external thermal and memory guards active.

## Reproduction

Build against a matching Kettle source tree with shared libraries. Set MODEL to the local GGUF, CORES to seven physical CPU IDs and LIB to the directory containing the compiled libraries. For KQ3S use the fixed tensor file in **both** arms. Use the same file in both arms on Q3_K_M too. Use separate processes to switch libraries. Do not enable MTP on a file without MTP tensors.

```sh
bash build.sh "$ENGINE_SRC" "$LIB"
python3 -B check.py
export KETTLE_TWOSTAGE_HEAD=1 KETTLE_TWOSTAGE_HEAD_STATS=1
export KETTLE_TWOSTAGE_HEAD_HOT_ROWS=32768 KETTLE_MMID_PAD2=1 KETTLE_MMID_BLOCK2=1
export SPEC_MTP_MAX=3 SPEC_SAM_MAX=8 N_BATCH_THREADS=7
unset KETTLE_UK126_MAP KETTLE_UK126_E8 KETTLE_KQ3S_WHT KETTLE_UK062_BP KETTLE_Q3K_PREFETCH
LD_LIBRARY_PATH="$BASE_LIB" taskset -c "$CORES" ./quality "$MODEL" cases.tsv base.jsonl none,sam,mtp 48 4
KETTLE_UK062_BP=1 LD_LIBRARY_PATH="$LIB" taskset -c "$CORES" ./quality "$MODEL" cases.tsv trial.jsonl none,sam,mtp,ng43 48 4
python3 -B compare.py base.jsonl trial.jsonl
```

On Q3_K_M omit MTP, use KETTLE_Q3K_PREFETCH=1 in place of the packing flag and leave mixed-expert maps unset. An enabled flag alone gives no evidence a kernel was reached. Check the R8 path for mode 2 and nonzero grouped routes. The comparison tool expects one baseline arm per mode. THREADS_0, THREADS_1, etc. override decode threads for each zero-indexed arm. CACHE_0, CACHE_1, etc. accept qq for Q4_0, ee for Q8_0, eq for Q8_0 keys plus Q4_0 values and hh for F16.

## Reading the results

Decode speed is generated tokens divided by summed decode time. The second rate adds prefill time. EOG counts as a generated token. The final prompt token is the first decode input. Both rates exclude startup, tokenization, context creation, client time and queueing. Model load is repeated as metadata in each JSON record and should be counted only once per process. Each prompt clears memory. Temperature is zero, the cap is 48 tokens and each context has 1,024 positions.

Check the first requested Python function against small fixed examples, the first JSON line for exact field values and types and the first three copied lines verbatim. Python evaluation is limited to an allowlist and runs in an isolated interpreter subprocess with resource limits. Use only on the included local benchmark outputs in a disposable environment. The checker does not evaluate arbitrary whole programs. A matched failure is still a failure. Compare complete token sequences within a mode and across modes separately. Sampling and long-context chat quality are outside this suite.

## Standalone experiments

Run the commands in each study from `engine/quality` with absolute paths. Set `LIB` to the M06 build directory containing the shared libraries, and set `ENGINE` and `M06_SRC` to the matching source tree. Each program accepts local files. The package includes synthetic evaluation prompts. It does not download models or control host services.

- [Draft shortlists and head distributions](live/draft/README.md) and [external proposals](live/external/README.md)
- [Expert routing](live/replay/README.md) and [measurement limits](live/replay/PROBE-REVIEW.md)
- [Expert representation test](live/codec/README.md)
- [Precomputed prefix timings](live/warm/README.md)
- [UK-207 calibration and six-core queue comparisons](live/calibrated/README.md)
- [32K draft and two-stage head](live/blend/README.md) · [M07 experimental whole-expert queue](live/uk207m07/README.md)
