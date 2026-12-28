# Testing the inference changes

This branch brings five research items into the repository. No service is restarted by the build or tests. The CPU output checks and stricter routing are opt-in. The standalone streaming guard and masked scorer have separate callers and tests.

| Item | Where it runs | Remaining limitation |
|---|---|---|
| UK-163 · KQ3S head indexing | [Follow-up patch](../patches/README.md) for two existing ggml extension variants | The test compiles the actual repacking loops. A full engine and model test is still needed. |
| UK-166 · Exact constrained scoring | [C++ masked argmax](../include/kettle/twostage_head.hpp) | The caller must supply the entire legal set and an exact row scorer. No live grammar hook is installed. |
| UK-231 · Router admission | [Python router](../tools/kettle_router.py), with `--strict-coexistence` | Only submissions passing through this router can be reserved atomically. |
| UK-233 · Output checking | [Incremental C++ guard](../include/kettle/streaming_guard.hpp) and a separate buffered Python CPU response check | Both check structure. Applications must verify the meaning of a result separately. |
| UK-150 · Checkpoint reuse | [Offline token replay](../tools/kettle_prefix_replay.py) | Compares prefill work under two policies without changing the model server's cache. |

## Router

Start the router only in an isolated test setup with your own local backends. The following example binds loopback and assumes that the two upstream endpoints support the OpenAI chat API and llama.cpp-style `/slots`.

```sh
python3 tools/kettle_router.py --port 19080 --strict-coexistence \
  --host-profile cometlake-ddr4 \
  --gpu-url http://127.0.0.1:19081 --cpu-url http://127.0.0.1:19082
```

Strict mode limits local concurrency to at most two GPU requests and one CPU request. A lower configured limit wins. It checks observed occupancy and local reservations conservatively, which can underfill capacity while the same request appears in both places. Other clients can still race the observation. An unavailable, malformed or full slot list prevents admission. Strict mode refuses an exhausted chain with HTTP 503. After headers have started, a failed relay cannot switch to another upstream.

Strict mode requires CPU telemetry and available memory. On Linux the router uses the hottest recognized CPU package or firmware CPU sensor. The default CPU shedding threshold is 76°C, subject to tighter preset limits. At the configured host limit (80°C for Comet Lake or auto, 85°C for Raptor Lake), both local routes are held. A thermal lockout file also blocks both. A cooldown and spaced clean polls precede recovery. Active swap or less than 2 GiB available inhibits CPU admission. See [resident inference](RESIDENT_INFERENCE.md) for the separate host memory profile.

The 1.7% slowdown setting applies to estimated GPU throughput loss once concurrent evidence exists. It is a routing threshold, not a measured guarantee. Strict admission does not cancel existing work or replace an external temperature watchdog. The router has no direct reading of GPU hotspot or memory temperature on hardware that does not export those sensors.

### Response checks

Use `--enable-sidecar-output-guard` for CPU response checks alone. Strict mode also enables them. The router accepts at most 4 MiB of upstream body per guarded response. It buffers the entire CPU response, including SSE, before sending headers. This delays the first byte and prevents a partial tool call from being forwarded before a later syntax failure. GPU streaming is unchanged. A clean response preserves the original body and carries `X-Kettle-Quality-Guard: syntax-only`. Rejected responses return HTTP 502 and are excluded from successful affinity updates.

The supported SSE subset is OpenAI-style data events with a final `[DONE]` and a normal stop or tool-calls finish reason per choice. Comments are allowed. Legacy function_call payloads, non-text content parts, truncated replies and other finish reasons are rejected. The guard checks strict JSON for declared JSON output and tool arguments, plus long character runs. It does not implement a JSON Schema engine, verify a tool name against an allowlist or check a numerical answer. Long intentional repetitions may be rejected. Buffered responses do not supply token timing estimates.

The independent C++ `kettle::guard::StreamingGuard` consumes fragments before end of stream. Set `StreamingGuardConfig::enabled`, choose the mode, check every `feed_chunk` return and inspect `finish()`. A semantic handoff still needs a downstream verifier. See [the regression cases](../tests/test_kettle_streaming_guard.cpp) for UTF-8, schema and framing examples. This parser is distinct from the fixed-vocabulary cooperative mask generator.

## Scoring and replay

The masked argmax callback now requires a vocabulary size. Use `masked_argmax(ids, vocab_size, score_row)` or `masked_argmax(ids, logits_span)`. Up to 256 unique legal IDs are evaluated. Ties choose the smallest ID. Invalid IDs, an empty set, exceeded limits or non-finite scores yield an uncertified result. Callers must handle that result explicitly, for example by falling back to dense scoring with the grammar applied.

For checkpoint replay use a local trace with opaque integer scopes and token IDs. Do not publish traces. The tool's help documents cut positions, resets and generated tokens. The two runs use the same trace and memory budget.

```sh
python3 tools/kettle_prefix_replay.py --max-checkpoints 4 --cache-mib 512 trace.jsonl
```

A positive `fifo_minus_lcp_tokens` indicates fewer prompt tokens processed under the prefix-aware policy. Compare short conversations and changing prefixes too. Saved tokens do not establish end-to-end speed, since the replay omits restore and allocation costs.

## Offline checks

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
python3 -B -m unittest discover -s tests -p 'test_kettle_*.py'
python3 -B tools/kettle_cli.py selftest
```

The Python suite uses temporary directories, synthetic telemetry and ephemeral loopback ports. Git and a C++17 compiler are required for the extracted-loop regression. The main project uses C++20.
