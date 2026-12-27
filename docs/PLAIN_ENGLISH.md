# Running a Second AI Model on Your CPU Without Slowing Down Your GPU

**The technical version:** [UsualKettle: GPU-Coexistent Sub-4-Bit CPU Sidecar Inference on Consumer Intel DDR4 Processors](/research/usualkettle-paper) — the full technical write-up and benchmark log, with every measurement, table, and failure case. This post is the same work in plain English.

## Key Takeaways

- Most desktop AI setups leave the CPU and system memory sitting mostly idle while the graphics card (GPU) does all the work. **UsualKettle** runs a second, independent AI model on the CPU at the same time — using standard desktop parts and zero special hardware.
- On our older 10th-gen Intel desktop (i9-10900 + RTX 3090), running a 7-billion-parameter AI sidecar alongside a 30-billion-parameter model on the GPU added **6.27 chunks/s** of extra output while slowing the GPU by only **0.30%** (versus **3.86%** with stock settings).
- A 31-billion-parameter "specialist team" model (Mixture-of-Experts) can actually run *faster* on a CPU than a standard 7-billion-parameter model, because it only reads the small team of experts it needs for each word instead of reading every single page.
- A "rough sketch, then exact check" trick for picking the next word cut the final step down to checking an average of **66 words out of 152,064** — producing **zero differences** in greedy output while lifting speed from **11.86 to 18.79 tokens/s (+58.4%)** on four CPU cores.
- We also recorded what broke: naive 3-bit rounding hurt quality (**10.95** vs **9.49** error), squeezing a 7B model down to 2.61 bits more than doubled its error (**8.10 → 17.42**), and compressing the memory gates of a hybrid Mamba-2 model destroyed it completely (**897.86** error).

**Verity AI Solutions — Science, Engineering & Research & Development Departments**  
Plain-English companion to the UsualKettle research paper | December 2026

**Keywords:** CPU inference; GPU coexistence; memory bandwidth; Mixture-of-Experts; quantization; two-stage output head; Intel Core; hybrid SSM; Mamba-2.

## What were we trying to do?

If you run a local AI model on a home desktop, your graphics card (GPU) usually does all the heavy lifting. Think of it like a high-speed stove: it cooks one big meal fast using its own super-fast built-in memory. Meanwhile, right next to it, your regular computer processor (CPU) and its large pool of system memory (RAM) sit there like a huge kitchen pantry with almost nobody using it.

We wanted to know if we could put a second AI chef to work in that idle pantry — running a completely separate AI model on the CPU — without bumping elbows with the GPU chef or slowing down the main meal.

To do that, we built **UsualKettle**, a lightweight, zero-dependency C++20 runtime that carefully paces CPU memory traffic, packs AI weights more tightly, and avoids waking up the wrong CPU cores.

## 1. Why naive CPU sharing slows down your GPU

Running a language model on a CPU is rarely limited by math speed. It is limited by how fast data can travel down the highway from system RAM into the CPU chip.

Even a model running mostly on a GPU still needs to merge onto that same highway briefly to send instructions and move data back and forth. If you launch a stock CPU AI server with all your cores spinning at full tilt, it fills every lane of that memory highway and packs the waiting line at the on-ramp. When the GPU needs to pass through, it gets stuck in traffic.

In our test on our older 10th-gen Intel desktop (i9-10900 + RTX 3090), launching a stock `llama.cpp` server across 10 threads flooded **33.97 GB/s** of memory traffic. That slowed the GPU down by **3.86%** and added **30.3 milliseconds** to the wait for the first word.

UsualKettle keeps the CPU sidecar polite: it pins it to a few dedicated performance cores, lowers its operating-system priority, turns off busy-wait spinning, and shrinks how much data needs to travel per word.

## 2. Why a 31B "specialist team" is faster than a 7B "read every page" model

This is the part that surprises most people: **a bigger model can be much faster to run on a CPU if it is built the right way.**

A standard "dense" 7-billion-parameter model (like Qwen2.5-7B-Instruct) is like a thick reference book where you have to **read every single page** just to write the next word. Even when compressed to 2.61 bits per weight, it has to pull roughly **1.88 GB** of data off your memory highway for every single word it writes (with our two-stage output head turned on).

A Mixture-of-Experts (MoE) model — like Cascade-3 (a 31.58-billion-parameter hybrid model where only about 3.5 billion parameters activate at once) — is like a **team of specialists**. For each word, a quick coordinator picks only the handful of specialists that matter and leaves the rest of the team sitting quietly in RAM. With our 3-bit expert compression (`M1.2_q50`), the model file is **13.80 GB**, yet it only reads **1.79 GB** per word — slightly *less* data than the 7B model!

| Model on the CPU Sidecar | Total Size | Data Read per Word | Solo CPU Speed (`4P` + two-stage head) |
|---|---:|---:|---:|
| Dense 7B (`Qwen2.5-7B-Instruct`, standard `Q4_K_M`) | `4.46 GiB` (`4.91 bits/w`) | ~`4.5 GB` | `7.95 tok/s` (13th-gen) |
| Dense 7B (`Qwen2.5-7B-Instruct`, `KLAT_E8_128`) | `2.37 GiB` (`2.61 bits/w`) | `1.88 GB` (`1,792 MiB`) | `18.34 tok/s` (`tg128`, 13th-gen) |
| 31B Specialist Team (`Cascade-3`, `M1.2_q50`) | `12.85 GiB` (`13.80 GB`) | `1.79 GB` | `17.25 tok/s` (`tg128`, 13th-gen) |

A 31B model with far more total knowledge ran nearly as fast as a heavily compressed 7B model — while keeping much stronger quality (**10.95** error vs **17.42** error on WikiText-2, though on different chunk counts).

## 3. A rough sketch, then an exact check

Even after shrinking a model's main body, the very last step of writing a word is surprisingly expensive. Every single time the AI wants to pick the next word, it has to score its entire vocabulary — **152,064 possible words** — before choosing the winner.

Reading the exact scores for all 152,064 words on every single step wastes precious memory highway bandwidth.

So we used a **two-stage output head** — think of it like sorting job applications:

1. **Rough sketch (Stage 1):** Quickly scan all 152,064 candidates using a compact, simplified copy (`138.06 MiB`) to eliminate obvious losers and flag a tiny shortlist of finalists.
2. **Exact check (Stage 2):** Pull the full, exact scores *only* for those finalists and pick the true winner.

On real prompts with `Qwen2.5-7B-Instruct`, Stage 2 only had to double-check an average of **66.43 words out of 152,064** — less than **0.05%** of the vocabulary. Across 3 test prompts (384 generated tokens), it produced **0 byte differences** compared to checking every word the slow way, with **0.00% fallbacks**.

On our newer 13th-gen Intel desktop (i9-13900KF), combining our newer `8×4` kernel layout with this two-stage output head jumped real-prompt generation on 4 performance cores from **11.86 tokens/s** to **18.79 tokens/s (+58.4%)** — and reached **19.24 tokens/s** on 8 performance cores, pulling **36.19 GB/s** on a DDR4-3200 memory bus whose measured peak is **37.92 GB/s**.

## 4. Older hardware actually slowed the GPU down *less*

One of our most surprising findings came from running the exact same tests on two very different desktops:

- **Our older 10th-gen Intel desktop (i9-10900 + RTX 3090):** 10 homogeneous performance cores, **43.78 GB/s** peak memory read.
- **Our newer 13th-gen Intel desktop (i9-13900KF + RTX 3090 Ti):** 8 performance cores plus 16 efficiency cores, **37.92 GB/s** peak memory read.

| Setup | GPU Alone (`chunks/s`) | GPU + CPU Sidecar (`chunks/s`) | GPU Change | CPU Sidecar (`chunks/s`) | Memory Traffic (Total) | Extra System Power |
|---|---:|---:|---:|---:|---:|---:|
| 10th-gen + Stock `llama.cpp` (`Q4_K_M`, 10T) | `44.80` | `43.07` | **`-3.86%`** | `+8.00` | `33.97 GB/s` | `+32 W` |
| 10th-gen + Kettle `4P` (`Qwen2.5-7B KLAT_E8_128`) | `44.80` | `44.73 / 44.60` | **`-0.30%` mean** | `+6.27` mean | `12.71 / 12.35 GB/s` | `+33 W` |
| 10th-gen + Kettle `4P` (`Cascade-3 M1.2_q50`) | `46.31` | `45.70` | **`-1.30%`** | `+12.25` mean | `28.94–29.58 GB/s` | `+38 W` |
| 13th-gen + Kettle `2P` (`Qwen2.5-7B KLAT_E8_128`, gated) | `86.25` | `83.50` | **`-3.19%`** | `+5.50` | — | — |
| 13th-gen + Kettle `4P` (`Qwen2.5-7B KLAT_E8_128`, ungated) | `86.17` | `82.25` | **`-4.55%`** | `+13.42` | — | — |
| 13th-gen + Kettle `4P` (`Cascade-3 M1.2_q50`) | `135.97` | `128.04` | **`-5.84%`** | `+12.98` mean | `30.02–30.03 GB/s` | `+33 W` |

*Note: GPU and CPU speeds are measured in their own separate streams against a 30-billion-parameter model on the GPU. Each test is compared against its own solo baseline.*

Why did the **older** desktop slow down the GPU *less*? Because it didn't crowd its memory lanes as tightly.

- On `Qwen2.5-7B KLAT_E8_128`, the older 10th-gen CPU lacks newer decoding instructions (`GFNI`), so it worked at a calm **12.7 GB/s** instead of jamming the highway. That left the RTX 3090 practically untouched: **`-0.30%` throughput** and only **`+4.7 ms`** extra first-word delay (a **12.9× smaller dip** than naive stock settings).
- On `Cascade-3 M1.2_q50`, the older desktop read **29.0–29.6 GB/s** out of a **43.78 GB/s** ceiling (leaving plenty of open lanes) and kept the GPU dip to **`-1.30%`**. Meanwhile, the newer 13th-gen desktop read **30.0 GB/s** out of a narrower **37.92 GB/s** ceiling while feeding a much faster GPU (`135.97 chunks/s`), so the GPU dipped **`-5.84%`**.

In short, **headroom on the memory highway matters more than raw CPU age.**

## 5. What didn't work (and what broke completely)

Good engineering means reporting the dead ends right next to the wins. Here are the honest trade-offs and failures we hit:

| Experiment | What Happened | Plain-English Lesson |
|---|---|---|
| **Cascade-3 `M1.2_q50`** (naive 3-bit rounding) | Quality dropped from **`9.49` → `10.95`** perplexity | Our simple 3-bit packer uses `max / 3.5` with zero calibration or fine-tuning, leaving real quality on the table. |
| **Cascade-3 `M2_alllin`** (compressing Mamba-2 memory gates) | Error exploded to **`897.86`** | A model's internal memory gates are fragile — squeezing them aggressively destroys the model's coherence completely. |
| **Cascade-3 `M1.5_ssmq4`** (4-bit SSM projections) | Error jumped to **`17.80`** | Even lighter compression on the memory-state pathways caused a steep quality drop. |
| **Dense 7B `KLAT_E8_128`** (`2.61 bits/w`) | Error more than doubled: **`8.10` → `17.42`** | Squeezing a dense model down to 2.6 bits costs real accuracy — though it is still **7,074× better** than unrotated naive 2-bit (`123,204.48`, pure gibberish) at the exact same file size. |
| **Using Intel E-cores (`8E` / `6E`)** on 13th-gen | Worse GPU dip (**`-4.46%` / `-4.07%`**) than `2P` (**`-3.19%`**) | Waking the smaller efficiency cores pulls down the shared ring clock inside the chip, hurting the GPU more than using fewer performance cores. |
| **Manual cache-bypass prefetch (`PREFETCHNTA`)** | GPU dipped **`-7.34%` to `-7.63%`** | Bypassing the L2 cache fought against the chip's built-in prefetcher, so we left it turned off. |

*Note on power and heat:* On our older 10th-gen desktop in a compact chassis, a 5-core solo test briefly tripped our conservative **80.0°C** safety stop (`82.0°C` peak, zero hardware throttles), so we settled on **4 performance cores (`64–68°C` steady concurrent)** as the safe everyday setting.

## The bottom line

You do not need a second graphics card to run a second local AI model. With careful core pinning, tighter packing, and a two-stage output head that checks only ~66 finalist words instead of 152,064, **UsualKettle turns idle CPU and RAM into a real concurrent sidecar** — adding **6–13 chunks/s** of extra model output for roughly **33–38 W** of extra system power and as little as **0.30% to 1.30%** GPU slowdown on our older desktop.

**And we know where the remaining limits are:** a smarter, calibrated 3-bit quantizer is the clearest next win to close the **10.95 vs 9.49** quality gap on Cascade-3 without touching its fragile memory gates.

*Evidence note: all numbers in this article are drawn verbatim from UsualKettle's repository documentation, hardware benchmark logs, and WikiText-2 evaluation files collected on physical Intel 10th-gen (`i9-10900` + RTX 3090) and 13th-gen (`i9-13900KF` + RTX 3090 Ti) desktops. Perplexity scores are measured on WikiText-2 (`12×512` chunks for Qwen2.5-7B; `8×512` chunks for Cascade-3).*

## Relevant links

- [UsualKettle: GPU-Coexistent Sub-4-Bit CPU Sidecar Inference on Consumer Intel DDR4 Processors](/research/usualkettle-paper) — the full technical paper and benchmark log
- [UsualKettle on GitHub](https://github.com/cannitellinicholas-spec/usualkettle) — source code, patches, and benchmark scripts
- [Research at Usual](/research) — everything in this section
