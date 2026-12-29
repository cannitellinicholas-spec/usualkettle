# Eight-row bit-plane expert path

UK-062 is opt-in with `KETTLE_UK062_BP=1` at process start. It only selects mode 2 on a compatible x86 CPU with GFNI and AVX-VNNI. It preserves the original block allocation. Force AVX2, SQ pacing, an absent flag or an unsupported CPU leave the four-row path in place. Revert by ending the offline process, clearing the flag and starting a new process. Keep the UK-126 donor and map unset for matched-weight comparisons.

The loader packs eligible KQ3S_64 expert tensors using a separate tensor type implementation. Dense weights and E8 weights use their existing paths. Compare counters as well as outputs. A run with no routed slices cannot establish an effect. The model must be reloaded between layouts.

After applying the engine and building its shared libraries on Linux, set `SRC` to the absolute assembled engine source and `BUILD` to the build directory above its bin folder. Run from this directory.

```sh
bash link.sh "$SRC/ggml" "$BUILD" oracle
LD_LIBRARY_PATH="$BUILD/bin" bash check.sh ./oracle
```

The oracle creates synthetic tensors, a short-lived donor and mixed expert maps in a temporary directory. It checks floating-point results bit for bit, including nonuniform expert routing and fallback flags. A compatible Linux host is needed to exercise mode 2. Do not treat synthetic parity as model throughput.
