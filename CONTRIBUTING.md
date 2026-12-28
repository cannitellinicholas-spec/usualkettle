# Contributing to UsualKettle

Thanks for helping push Intel 10th–14th Gen CPU inference and GPU-coexistent sidecar serving forward!

## Design Principles

1. **Zero external runtime dependencies:** C++20 core + Python 3 stdlib tools (`tools/`). Linux `io_uring` is auto-detected and always paired with a portable `pread` fallback.
2. **Multi-ISA safety (`x86-64-v3` baseline):** Every `GFNI`, `AVX-VNNI`, and `WAITPKG` instruction must live inside an explicitly guarded `__attribute__((target(...)))` stub gated by runtime CPUID + OSXSAVE (`XCR0 & 0x6`). Zero AVX-512 / EVEX / `%zmm` instructions.
3. **TrueLine anti-cheat benchmarks:** Post-SRAM working sets (`>= 2×` total L2+L3), zero swap growth, untouched RAPL/MSR defaults, and **separate axes** for GPU (`:18081`) and CPU (`:18082`) throughput.
4. **Honest falsification:** Keep negative results and disabled defaults documented in `docs/BENCHMARKS.md`.

## Before Opening a PR

```bash
# Native build + unit tests
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Portable Comet Lake / x86-64-v3 build + forced AVX2 path
cmake -B build-v3 -DCMAKE_BUILD_TYPE=Release -DKETTLE_NATIVE=OFF -DCMAKE_CXX_FLAGS="-march=x86-64-v3"
cmake --build build-v3 -j
KETTLE_FORCE_AVX2=1 ctest --test-dir build-v3 --output-on-failure

# Zero-dep Python CLI self-tests
python3 tools/kettle_cli.py selftest

# Offline inference regression tests (router, governor, memory check, prefix replay, KQ3S patch)
python3 -B -m unittest discover -s tests -p 'test_kettle_*.py'
```

CI enforces all of the above plus an automated `objdump -d` ISA-leak gate across every ELF/Mach-O target, QEMU Skylake-Client non-`SIGILL` execution, ASan+UBSan, and `macos-15-intel` builds.
