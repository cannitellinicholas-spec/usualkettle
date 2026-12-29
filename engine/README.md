# UsualKettle CPU engine

This directory builds the integrated llama.cpp fork. The top-level CMake project builds the standalone runtime tools separately. The engine needs Git, Python 3.9+, CMake, a modern C++17 compiler and x86-64 hardware with AVX2, FMA and F16C. Build on the intended host when using native CPU features.

## Reproduce the source

Use a clean local checkout of [ggml-org/llama.cpp at 358311e](https://github.com/ggml-org/llama.cpp/commit/358311e5fea241d3d7ab045218a7d758f88ca475) or its extracted source archive. Run from the UsualKettle repository root. The destination must be new.

```sh
python3 engine/apply.py ../llama.cpp ../kettle-engine
python3 engine/apply.py --verify ../kettle-engine
bash engine/test.sh ../kettle-engine
```

The offline assembler checks the upstream revision for Git checkouts, verifies upstream file hashes, copies the source, applies the bundled hybrid and Neutrino upgrades, the remaining quantization hunk of the dossier and the integrated engine patch. It verifies the resulting 52 changed files before publishing the directory. The other dossier hunks overlap the upgrades. The KQ3S index fix is included. Applying those patches a second time would duplicate edits. For a source archive, the check covers the affected files only.

## Build on Linux

```sh
cmake -S ../kettle-engine -B ../build-engine -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON -DGGML_CUDA=OFF \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CONNECT=OFF
cmake --build ../build-engine -j2 --target llama-server llama-bench llama-quantize
../build-engine/bin/llama-server --version
```

No build command starts a listener, replaces a model or changes a service. Keep builds isolated from served binaries.

## What changed

| Area | Behavior and limits |
|---|---|
| UK-047 | The quantizer excludes SSM alpha and beta gate weights from ordinary quantization and selects F32 in the specialized MoE recipe. Keeping an original dtype cannot recover precision already lost in an existing file. |
| UK-112 | Per-thread decode guards apply FTZ and DAZ to recurrent kernels and restore MXCSR on scope exit. Subnormal state bits can change. |
| UK-090, 109, 111 | SAM requests recurrent state replay capacity. Adaptive MTP uses `--spec-draft-mtp-adaptive`. Explicit `--spec-kettle-sam-workspace DIR` enables a local suffix index capped at 131,072 tokens, 256 files and 16-token continuations. Use a dedicated directory of permitted, non-sensitive text. |
| UK-104 | Slot restore requires a complete matching fingerprint. Save invalidates stale markers before writing and publishes a marker after checkpoints and drafts succeed. The model label and byte size, cache types, context length and token count are compatibility checks. Same-size model changes can escape detection. Old snapshots without compatible markers must be regenerated. |
| UK-150 | Under a prompt cache byte limit, evict the least similar older entry using shared prefix length with the newest prompt. |
| UK-161, 162, 163, 165 | The optional two-stage head selects KQ2 on AVX2-only hardware, guards partial row groups and compares KQ2 residuals in the rotated basis. KQ3S packing follows the reference transpose. Exact shortlist marks survive the tail clamp and a barrier precedes extra-row writes. Sampling quality still requires a full-model comparison. |
| UK-166 | Legal-ID scoring accepts an explicit per-call mask. The caller must provide a complete legal set. The normal path has no such caller. |
| UK-035, 062, 063 | Experimental WHT quantization and standalone panel kernels remain outside the recommended profile. Leave WHT off with ordinary weights. The panel headers lack production dispatch. |

## Check an existing KAT-Coder file

```sh
python3 engine/tools/uk047_gguf_ssm_audit.py --expect-gates 60 --json model.gguf
```

The reader skips tensor data and bounds metadata reads. Exit 0 indicates matching distinct F32 gate pairs, 1 a read or parse failure for a single input, and 2 a recipe mismatch. This is a tensor-directory check. It cannot attest to the model payload or generated answers.

The offline test suite uses extracted packing and clamp code, synthetic GGUF headers, a quantization policy fixture, the slot helper, recurrent denormal fixtures and a masked-head run with GGML stubs. Full-model quality, concurrency and thermal results must be evaluated separately.
