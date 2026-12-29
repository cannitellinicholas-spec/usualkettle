# UsualKettle 2.5

This release extends the [2.0 integration](RELEASE-2.0.md). Use the [pinned CPU engine](../engine/README.md) to reproduce the fork and the [validation guide](EVALUATION.md) to run offline checks. The [264-row input ledger](AGY-264.csv) records what existed **before** this release. [Measurements](LINUX-2.5.md) keep standalone speed, full-weight throughput and response correctness separate.

## Runtime path

1. The router classifies a request and checks the applicable host budget, slot occupancy and local reservations in strict coexistence mode. Temperature, missing readings and memory pressure can block admission.
2. The [KQ3S repacker](../engine/R4K4.md) transposes low bit pairs and interleaves the high nibbles with SSE2. The CPU fork applies the model-specific conversion, cache and optional output-head logic from 2.0. A [four-row GDN kernel](../engine/UK-114.md) handles eligible scalar-decay, 128-wide updates on AVX2/FMA. Other shapes retain their previous path.
3. During a strict local CPU request, a per-request guard samples the CPU temperature every 100 ms while waiting for headers and output. A missing reading or the lower of the configured host ceiling and shed threshold interrupts the owned upstream socket. This includes auxiliary CPU verification. A thermal interruption returns 503 for primary requests and does not issue a second generation. Reopening requires the thermal cooldown, fresh readings and two consecutive observations of available capacity. This assumes a dedicated single-slot CPU backend. Slot samples cannot identify which request completed.
4. The CPU path buffers guarded responses. Enable `--strict-sidecar-contract` to enforce a supported subset of the request's tool and JSON declarations before releasing bytes. See the [response contract](SIDECAR_CONTRACT.md). An application still needs to score the content.
5. The offline receipt checker validates the recorded plan, prompt digest, identity, times, exit, completion reason, and expected answer. It handles exact integer-array tasks. It never dispatches jobs.

## Follow-up decisions

| AGY item | Included | Scope |
|---|---|---|
| UK-114 | Four-row AVX2/FMA specialization with independent numerical oracle | Preserves eager updates. Lazy decay stays deferred |
| UK-163 | Correct KQ3S head-packer indexing and an extracted regression in 2.0 | Full-model head-on parity and coexistence are separate gates |
| UK-210 | Alternating four/six-thread experiment and conservative selection tool | Only for the tested model and isolated CPU workload |
| UK-233 / UK-236 | Strict CPU response contract and malformed-stream checks | No tool execution and no automatic model replacement |
| UK-242 | Plot only recorded speedups or the documented range | Generated intermediate bars removed |
| UK-247 | In-flight thermal monitoring, scoped socket shutdown and readmission tests | A loopback fixture confirms disconnect. No induced overheating or live cancellation claim |
| UK-264 | Offline dispatch record and keyed result checks | The external queue remains separately configured |

The old Aurora script now exits with an explicit warning. This release makes no fan or firmware changes. The router covers its own local requests only. Standalone builds and benchmarks require an independent host monitor and exclusive capacity.

## Verification

Run the 2.0 test commands, then use the following commands from the repository root.

```sh
python3 -B tools/evaluation/choose_threads.py docs/measurements-v25/raptor-sweep.json
python3 -B tools/evaluation/choose_threads.py docs/measurements-v25/comet-sweep.json
python3 -B engine/apply.py --verify ../kettle-engine
```

For a standalone integer-array check, run `python3 tools/evaluation/receipt.py plan.json prompt.txt response.json expected.json`. The key file contains the expected array. The plan must predate submission. Store job metadata and raw answers outside the source repository.

Keep candidate binaries isolated until matched tool-use quality, live concurrency with the GPU and host-specific guard behavior are established.
