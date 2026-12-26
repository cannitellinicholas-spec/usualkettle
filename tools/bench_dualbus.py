#!/usr/bin/env python3
"""Concurrent dual-bus benchmark ("gen while you gen") for UsualKettle.

Default mode uses matched-window SSE streaming to achieve >=95% true steady-state
wall-clock overlap between the fast GPU server (:18081) and CPU sidecar (:18082),
reporting window tok/s, overlap %, TTFT p50, ITL p50/p95, RAM/swap, temp, and GPU status.
Pass --legacy-single for the old single-shot non-streaming mode.

Stdlib only — zero third-party deps.
"""

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import time
import urllib.request


PROMPT_GPU = (
    "Explain in thorough technical detail how dual-channel DDR4 memory bandwidth, "
    "L2/L3 cache hierarchy, and DRAM row-buffer locality govern autoregressive LLM "
    "token generation on modern desktop CPUs. Cover quantization bit-width, batch size, "
    "and hybrid P-core/E-core scheduling trade-offs with concrete examples."
)
PROMPT_CPU = (
    "Write a detailed explanation of why separating performance cores and efficiency "
    "cores matters for CPU matrix-vector inference on hybrid Intel processors, covering "
    "memory bandwidth saturation, cache sharing, barrier latency, and GPU coexistence."
)


def read_temp_c():
    for root in ("/sys/class/hwmon",):
        if not os.path.isdir(root):
            continue
        for d in sorted(os.listdir(root)):
            name_p = os.path.join(root, d, "name")
            if not os.path.isfile(name_p):
                continue
            name = open(name_p).read().strip()
            if name in ("coretemp", "k10temp"):
                t_p = os.path.join(root, d, "temp1_input")
                if os.path.isfile(t_p):
                    return int(open(t_p).read().strip()) / 1000.0
    return -1.0


def read_mem_swap():
    info = {}
    if os.path.isfile("/proc/meminfo"):
        for line in open("/proc/meminfo"):
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1]) / (1024.0 * 1024.0)
    avail = info.get("MemAvailable", -1.0)
    swap_used = info.get("SwapTotal", 0.0) - info.get("SwapFree", 0.0)
    return avail, swap_used


def fetch_model_id(base_url):
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/models")
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        items = data.get("data") or []
        return items[0]["id"] if items else "default"


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_completion_single(label, base_url, model_id, prompt, max_tokens):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0

    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    gen_tokens = timings.get("predicted_n") or usage.get("completion_tokens") or 0
    pp_tokens = timings.get("prompt_n") or usage.get("prompt_tokens") or 0
    tg_tps = timings.get("predicted_per_second")
    pp_tps = timings.get("prompt_per_second")
    if tg_tps is None and dt > 0:
        tg_tps = gen_tokens / dt
    if pp_tps is None:
        pp_tps = 0.0
    return {
        "label": label,
        "elapsed_s": dt,
        "pp_tokens": pp_tokens,
        "pp_tps": pp_tps,
        "gen_tokens": gen_tokens,
        "tg_tps": tg_tps or 0.0,
    }


def run_sse_window(label, base_url, model_id, prompt, max_tokens, t_win_start, t_win_end):
    """Stream /v1/chat/completions continuously until t_win_end, collecting token timestamps."""
    ttfts_ms = []
    itls_ms = []
    all_tok_ts = []
    win_tok_count = 0
    reqs = 0
    first_active = None
    last_active = None

    while time.perf_counter() < t_win_end:
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
        }
        req = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_req = time.perf_counter()
        t_prev = None
        first_seen = False
        reqs += 1
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw in resp:
                    now = time.perf_counter()
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        evt = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = evt.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content") or delta.get("reasoning_content") or ""
                    if not text:
                        continue

                    if first_active is None:
                        first_active = now
                    last_active = now

                    if not first_seen:
                        first_seen = True
                        if t_win_start <= now <= t_win_end:
                            ttfts_ms.append((now - t_req) * 1000.0)
                    else:
                        if t_prev is not None and t_win_start <= now <= t_win_end:
                            itls_ms.append((now - t_prev) * 1000.0)
                    t_prev = now

                    if t_win_start <= now <= t_win_end:
                        win_tok_count += 1
                        all_tok_ts.append(now)
                    if now >= t_win_end:
                        break
        except Exception as e:
            if time.perf_counter() < t_win_end:
                raise e

    win_s = max(1e-6, t_win_end - t_win_start)
    # Use actual event span inside window if slightly short, else full window
    tg_tps = win_tok_count / win_s
    return {
        "label": label,
        "reqs": reqs,
        "win_tokens": win_tok_count,
        "win_s": win_s,
        "tg_tps": tg_tps,
        "ttft_p50_ms": percentile(ttfts_ms, 50) if ttfts_ms else 0.0,
        "itl_p50_ms": percentile(itls_ms, 50) if itls_ms else 0.0,
        "itl_p95_ms": percentile(itls_ms, 95) if itls_ms else 0.0,
        "first_active": first_active or t_win_start,
        "last_active": last_active or t_win_start,
    }


def print_gpu_stat():
    try:
        gpu_stat = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=5
        ).strip()
        print(f"GPU status:     {gpu_stat}")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-url", default="http://127.0.0.1:18081")
    ap.add_argument("--cpu-url", default="http://127.0.0.1:18082")
    ap.add_argument("--measure-window-s", type=float, default=12.0)
    ap.add_argument("--warmup-s", type=float, default=2.0)
    ap.add_argument("--gpu-max-tokens", type=int, default=1024)
    ap.add_argument("--cpu-max-tokens", type=int, default=128)
    ap.add_argument("--legacy-single", action="store_true")
    args = ap.parse_args()

    gpu_model = fetch_model_id(args.gpu_url)
    cpu_model = fetch_model_id(args.cpu_url)
    print("=== UsualKettle Dual-Bus Benchmark ('Gen While You Gen') ===")
    print(f"GPU (:18081): {gpu_model}")
    print(f"CPU (:18082): {cpu_model}")

    # Short warmup
    run_completion_single("gpu-warm", args.gpu_url, gpu_model, "Say hi.", 16)
    run_completion_single("cpu-warm", args.cpu_url, cpu_model, "Say hi.", 8)

    if args.legacy_single:
        avail0, swap0 = read_mem_swap()
        temp0 = read_temp_c()
        solo_gpu = run_completion_single("solo-gpu", args.gpu_url, gpu_model, PROMPT_GPU, 128)
        solo_cpu = run_completion_single("solo-cpu", args.cpu_url, cpu_model, PROMPT_CPU, 64)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fg = ex.submit(run_completion_single, "conc-gpu", args.gpu_url, gpu_model, PROMPT_GPU, 128)
            fc = ex.submit(run_completion_single, "conc-cpu", args.cpu_url, cpu_model, PROMPT_CPU, 64)
            conc_gpu = fg.result()
            conc_cpu = fc.result()
        avail1, swap1 = read_mem_swap()
        temp1 = read_temp_c()
        gpu_delta_pct = ((conc_gpu["tg_tps"] - solo_gpu["tg_tps"]) / solo_gpu["tg_tps"] * 100.0) if solo_gpu["tg_tps"] > 0 else 0.0
        cpu_delta_pct = ((conc_cpu["tg_tps"] - solo_cpu["tg_tps"]) / solo_cpu["tg_tps"] * 100.0) if solo_cpu["tg_tps"] > 0 else 0.0
        print("\n--- Legacy Single-Shot Results ---")
        print(f"Solo GPU:       {solo_gpu['tg_tps']:7.2f} tok/s ({solo_gpu['gen_tokens']} toks, {solo_gpu['elapsed_s']:.2f}s)")
        print(f"Solo CPU:       {solo_cpu['tg_tps']:7.2f} tok/s ({solo_cpu['gen_tokens']} toks, {solo_cpu['elapsed_s']:.2f}s)")
        print(f"Concurrent GPU: {conc_gpu['tg_tps']:7.2f} tok/s ({gpu_delta_pct:+.2f}% vs solo)")
        print(f"Concurrent CPU: {conc_cpu['tg_tps']:7.2f} tok/s ({cpu_delta_pct:+.2f}% vs solo)")
        print(f"Combined:       {conc_gpu['tg_tps'] + conc_cpu['tg_tps']:7.2f} tok/s")
        print(f"RAM/Swap:       MemAvail {avail0:.2f} -> {avail1:.2f} GiB | Swap {swap0:.3f} -> {swap1:.3f} GiB")
        print(f"CPU pkg temp:   {temp0:.1f} -> {temp1:.1f} C")
        print_gpu_stat()
        return

    print(f"Mode:         Matched-window SSE (warmup {args.warmup_s:.1f}s + window {args.measure_window_s:.1f}s)")
    avail0, swap0 = read_mem_swap()
    temp0 = read_temp_c()

    t0 = time.perf_counter()
    solo_gpu = run_sse_window("solo-gpu", args.gpu_url, gpu_model, PROMPT_GPU,
                              args.gpu_max_tokens, t0 + args.warmup_s, t0 + args.warmup_s + args.measure_window_s)

    t1 = time.perf_counter()
    solo_cpu = run_sse_window("solo-cpu", args.cpu_url, cpu_model, PROMPT_CPU,
                              args.cpu_max_tokens, t1 + args.warmup_s, t1 + args.warmup_s + args.measure_window_s)

    # Concurrent matched window: both loops run continuously through [t_win_start, t_win_end]
    tc = time.perf_counter()
    t_win_start = tc + args.warmup_s
    t_win_end = t_win_start + args.measure_window_s
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fg = ex.submit(run_sse_window, "conc-gpu", args.gpu_url, gpu_model, PROMPT_GPU,
                       args.gpu_max_tokens, t_win_start, t_win_end)
        fc = ex.submit(run_sse_window, "conc-cpu", args.cpu_url, cpu_model, PROMPT_CPU,
                       args.cpu_max_tokens, t_win_start, t_win_end)
        conc_gpu = fg.result()
        conc_cpu = fc.result()

    avail1, swap1 = read_mem_swap()
    temp1 = read_temp_c()

    ov_start = max(conc_gpu["first_active"], conc_cpu["first_active"])
    ov_end = min(conc_gpu["last_active"], conc_cpu["last_active"])
    tot_start = min(conc_gpu["first_active"], conc_cpu["first_active"])
    tot_end = max(conc_gpu["last_active"], conc_cpu["last_active"])
    overlap_pct = (max(0.0, ov_end - ov_start) / max(1e-6, tot_end - tot_start)) * 100.0

    gpu_delta_pct = ((conc_gpu["tg_tps"] - solo_gpu["tg_tps"]) / solo_gpu["tg_tps"] * 100.0) if solo_gpu["tg_tps"] > 0 else 0.0
    cpu_delta_pct = ((conc_cpu["tg_tps"] - solo_cpu["tg_tps"]) / solo_cpu["tg_tps"] * 100.0) if solo_cpu["tg_tps"] > 0 else 0.0
    combined_tps = conc_gpu["tg_tps"] + conc_cpu["tg_tps"]

    print("\n--- Matched-Window SSE Results ---")
    print(f"Overlap:        {overlap_pct:6.1f}% active stream overlap")
    print(f"Solo GPU:       {solo_gpu['tg_tps']:7.2f} chunks/s ({solo_gpu['win_tokens']} in {solo_gpu['win_s']:.1f}s, "
          f"TTFT p50 {solo_gpu['ttft_p50_ms']:.1f} ms, ITL p50/p95 {solo_gpu['itl_p50_ms']:.1f}/{solo_gpu['itl_p95_ms']:.1f} ms)")
    print(f"Solo CPU:       {solo_cpu['tg_tps']:7.2f} chunks/s ({solo_cpu['win_tokens']} in {solo_cpu['win_s']:.1f}s, "
          f"TTFT p50 {solo_cpu['ttft_p50_ms']:.1f} ms, ITL p50/p95 {solo_cpu['itl_p50_ms']:.1f}/{solo_cpu['itl_p95_ms']:.1f} ms)")
    print(f"Concurrent GPU: {conc_gpu['tg_tps']:7.2f} chunks/s ({gpu_delta_pct:+.2f}% vs solo, "
          f"ITL p50/p95 {conc_gpu['itl_p50_ms']:.1f}/{conc_gpu['itl_p95_ms']:.1f} ms)")
    print(f"Concurrent CPU: {conc_cpu['tg_tps']:7.2f} chunks/s ({cpu_delta_pct:+.2f}% vs solo, "
          f"ITL p50/p95 {conc_cpu['itl_p50_ms']:.1f}/{conc_cpu['itl_p95_ms']:.1f} ms)")
    print(f"Combined:       {combined_tps:7.2f} chunks/s simultaneously across two different models!")
    print(f"RAM/Swap:       MemAvail {avail0:.2f} -> {avail1:.2f} GiB | Swap {swap0:.3f} -> {swap1:.3f} GiB")
    print(f"CPU pkg temp:   {temp0:.1f} -> {temp1:.1f} C")
    print_gpu_stat()


if __name__ == "__main__":
    main()