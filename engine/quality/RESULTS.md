# KAT-Coder CPU benchmark results

All rates are tokens per second. Prefill counts prompt tokens before the first decode call. The final prompt token enters decode. Decode counts generated tokens over generation time, including proposals, verification and rejection. Output including prefill divides generated tokens by total prefill and generation time. None of the three rates include startup, tokenization, network or queue time.

## M06 and the released v2.5 runtime

|Model|Run|Build|Decode threads|Repeats|Prefill|Decode|Output including prefill|Passed|Same tokens|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|Q3_K_M|R08|v2.5|4|4|69.54|17.05|13.53|20/32|32/32|
|Q3_K_M|R08|M06|6|4|68.09|18.78|14.53|20/32|32/32|
|KQ3S|R10|v2.5|4|2|99.28|23.77|18.69|14/16|16/16|
|KQ3S|R10|v2.5|6|1|125.08|28.04|22.35|7/8|8/8|
|KQ3S|R10|v2.5|7|1|123.28|28.67|22.68|7/8|8/8|
|KQ3S|R10|M06|6|4|115.25|26.30|20.89|28/32|32/32|
|KQ3S|R10|M06|7|4|106.47|24.73|19.57|28/32|32/32|
|Q3_K_M|R19|v2.5|4|3|67.60|17.29|13.60|15/24|24/24|
|Q3_K_M|R19|v2.5|6|3|70.29|19.27|14.93|15/24|24/24|
|Q3_K_M|R19|M06|4|3|67.81|17.59|13.79|15/24|24/24|
|Q3_K_M|R19|M06|6|3|68.24|19.51|14.97|15/24|24/24|
|KQ3S|R19|v2.5|4|2|122.24|25.28|20.47|14/16|16/16|
|KQ3S|R19|v2.5|6|2|99.40|25.35|19.66|14/16|16/16|
|KQ3S|R19|M06|4|2|140.87|25.99|21.49|14/16|16/16|
|KQ3S|R19|M06|6|2|147.86|28.84|23.61|14/16|16/16|

These runs used seven prefill threads. Each repeat used the same eight [coding and structured-output tasks](cases.tsv), a 1,024-token context, Q4 keys and values, a 48-token output cap, greedy verification and no GPU layers. The GPUs were idle. KQ3S used the fixed KQ3S_64 checkpoint with a grafted MTP head, MTP3 and optional R8 packing on a hybrid i9-13900KF. Q3_K_M used SAM8 with the Q3_K prefetch option in the candidate on an i9-10900. The prefetch flag alone cannot establish which fast path ran.

Same tokens means an exact match to v2.5 with the same decoding mode, fixed file and host. Across the pooled six-thread repeats, all 104 completions matched the R06 same-policy reference token for token. Against the four-thread R06 greedy control, 59 of 104 full token streams matched. All 104 requested portions matched. On KQ3S, four of eight tasks per repeat differed only outside the requested portion. The checker takes the first function, first JSON line or first three copy lines. Matching a reference can repeat an error. The copy task failed on both hosts. On Q3_K_M, clamp and rename also failed. Repeats measure timing variability on these particular inputs. They add no new tasks.

R08 compared the complete configuration change. R10 swept threads. R19 compared both builds at matched thread counts. The Q3_K_M process order in R19 was baseline, candidate, candidate, baseline. KQ3S ran one candidate process followed by one baseline. Startup effects and order can bias attribution. The fastest individual seven-thread KQ3S repeat reached 29.26. The average for that configuration was 24.73. Across the six comparable M06 six-thread repeats, the pooled KQ3S rate was 27.10. Across seven such Q3_K_M repeats it was 19.09.

## M07 · Whole-expert queue

| R8, 6 decode and 6 prefill threads | Prefill | Decode | Output including prefill | Passed | Same tokens |
|---|---:|---:|---:|---:|---:|
|Static|129.99|28.33|22.71|28/32|32/32|
|Dynamic|126.49|28.38|22.62|28/32|32/32|

The default-off queue changed decode by **+0.15%** and the combined output rate by **-0.43%** on this suite. Four processes ran in static, dynamic, dynamic, static order, each with two repeats. The KQ3S fixed weights, six physical cores, Q4 KV cache, two-stage head, R8 layout and MTP3 were held constant. The operator test found zero mismatches in 28,508,160 compared values across two shapes, two layouts and both settings. The best individual queue repeat reached 29.28 tok/s. The pooled differences are small relative to run variation. Leave the queue disabled. M07 preserves the graph’s projection boundaries. It tests the dynamic queue independently of the earlier mixed-core ratio policy.

## M06 · Smaller draft projection

| 6 decode and 7 prefill threads | Prefill | Decode | Output including prefill | Passed | Same tokens |
|---|---:|---:|---:|---:|---:|
|Stock MTP|138.62|28.17|22.89|14/16|16/16|
|32K shortlist|147.62|28.02|23.05|14/16|16/16|
|Adaptive 32K|146.82|27.90|22.95|14/16|14/16|
|Utility controller|148.07|26.55|21.99|14/16|10/16|

The 32K shortlist matched the 650 stock tokens across both repeats. It provided no clear decode gain. Adaptive 32K changed one full completion on each pass. The utility controller changed three per pass. All eight differences were outside the requested portions. Each setting passed 14 of 16 checks. Keep the full draft and verify with the full target vocabulary. Each arm timed the same instrumentation, including draft work. Shortlist setup and model loading were excluded.

## Component decisions

- [Calibrated work allocation](live/calibrated/README.md) sped up isolated products by 25.1% against a fixed hybrid ratio. The result varied with routing on a full feed-forward layer. The six-P-core dynamic schedule won 131 of 132 pairs against equal allocation on the same P cores. Kernel timings cannot be added to decode gains.
- [Expert formats](live/codec/README.md) were evaluated on eight selected down projections at layer 3. Twenty of 49 candidate arms improved mean loss against fixed-weight FP32 replay over 195 held-out predictions. All 49 changed at least one top prediction. Keep the original file.
- [Early prefix processing](live/warm/README.md) reduced M06 median first-token time from 3.96 to 1.70 seconds on five expanded prompts repeated twice. The 128-token prefix cost 2.22 seconds before the request clock. This requires advance access to the prefix.
- Using the pinned [ik_llama.cpp CPU code](https://github.com/ikawrakow/ik_llama.cpp/commit/2bdaeff87b60f04b25577d7fc27b01fe4124243b), the AVX2 IQ2_XXS_R4, IQ3_XXS_R4 and IQ3_KT kernels took 1.59×, 1.88× and 5.02× as long as Q3_K at batch one on the i9-13900KF. The i9-10900 ratios were 1.65×, 2.33× and 3.85×. These are warm microbenchmarks on six dense expert matrices with seeded inputs. They do not cover the whole fork or an optimized deployment of each format.
