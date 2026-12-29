# Precompute a 128-token prefix

In each process, use the same input segmentation in four consecutive passes. Passes 0 and 3 charge both segments to the request. In passes 1 and 2 the timer starts just after the prefix has been evaluated. Every pass evaluates the prefix. The second timing simulates a request with a prefix already resident in the same context. This experiment has no background scheduler, cache sharing, queue, transport or server.

Start in `engine/quality` and apply the same head, KV and speculation settings as in the main benchmark. Set CORES to four physical CPU IDs for this experiment. LIB and BASE_LIB must be absolute paths to the candidate and baseline shared libraries.

```sh
bash live/warm/build.sh "$ENGINE_SRC" "$LIB"
mkdir warm-run
export N_BATCH_THREADS=4
KETTLE_Q3K_PREFETCH=0 LD_LIBRARY_PATH="$BASE_LIB" taskset -c "$CORES" live/warm/warm_probe "$MODEL" live/warm/longcases.tsv warm-run/matched.jsonl sam,sam,sam,sam 48 4
KETTLE_Q3K_PREFETCH=1 LD_LIBRARY_PATH="$LIB" taskset -c "$CORES" live/warm/warm_probe "$MODEL" live/warm/longcases.tsv warm-run/tuned.jsonl sam,sam,sam,sam 48 4
python3 -B live/warm/score.py warm-run
```

The first sampled token ends the TTFT measurement. Decode time includes verification of speculative tokens. The `with_all_work` rate adds the earlier segment back once. The `exact` column counts answers with the same token sequence as the first baseline run of that case. Each row includes five tasks repeated twice.
