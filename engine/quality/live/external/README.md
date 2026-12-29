# Two-model greedy verification

Use a real M06 CPU benchmark window, a KAT-Coder GGUF and Qwen3.5-0.8B-Q4_0. Start from the engine/quality directory.

```sh
export LD_LIBRARY_PATH="$LIB"
bash live/external/build.sh "${M06_SRC:?Set M06_SRC to the matching M06 engine checkout}" "$LD_LIBRARY_PATH"
live/external/external_probe "$MODEL" "$QWEN" trace/spec-live/short.tsv external.jsonl 24 4
python3 -B live/draft/analyze.py external.jsonl trace/spec-live/short.tsv none,external,tiered,tiered_gate 24
```

UK-100 exercises draft-simple when vocabulary checks pass. Every token's text and control/EOG semantics are checked. Prompts must tokenize identically. The fallback for a small vocabulary mismatch only passes IDs with matching text and semantic flags. Check the reported vocabulary counts and native_simple before interpreting the result. Width is three draft tokens. KAT emits the target argmax after every accepted prefix and rolls back rejected recurrent state. Qwen uses a separate context with a scratch branch. A compatible branch can be committed directly, otherwise the next request synchronizes the accepted history.

UK-084 tries SAM, a per-request next-token table seeded by prompt transitions and updated with the target's actual outputs, then Qwen. Qwen only receives deferred tokens when a request reaches that tier. The gated arm defers low-acceptance Qwen calls below 0.44 after six proposed tokens except for two probes every 32 opportunities. Qwen3.5-0.8B Q4_0 substitutes for the originally proposed 0.5B E8 drafter. Source arrays are ordered plain, SAM, recycled, Qwen. Include prefill when comparing the eager and deferred variants because the latter charges the initial Qwen synchronization to the decode loop.
