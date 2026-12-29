#!/usr/bin/env python3
"""TrueLine v1.0 Anti-Cheat Benchmark Suite for UsualKettle.

Runs `kettle-tune` + `kettle-bench` (+ optional `tools/bench_dualbus.py` SSE overlap test)
wrapped in unprivileged pre/post hardware & OS telemetry checks, emitting:
  - report.json      (cryptographically fingerprinted telemetry, consumable by tools/gen_charts.py)
  - REDDIT_TABLE.md  (copy-pasteable Markdown scorecard for r/LocalLLaMA & Hacker News)

Stdlib only — zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import tomllib  # Python 3.11+
except ImportError:
    tomllib = None  # type: ignore[assignment]


def read_first_line(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
    except Exception:
        return ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_flat_toml(text: str) -> Dict[str, Any]:
    if tomllib is not None:
        return tomllib.loads(text)
    root: Dict[str, Any] = {}
    sec: Dict[str, Any] = root
    for raw in text.splitlines():
        in_q = False
        buf: List[str] = []
        for ch in raw:
            if ch == '"':
                in_q = not in_q
            if ch == "#" and not in_q:
                break
            buf.append(ch)
        line = "".join(buf).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = root.setdefault(line[1:-1].strip(), {})
            continue
        if "=" not in line:
            continue
        k, v = [p.strip() for p in line.split("=", 1)]
        if v.startswith('"') and v.endswith('"'):
            sec[k] = v[1:-1]
        elif v in ("true", "false"):
            sec[k] = v == "true"
        elif v.startswith("[") and v.endswith("]"):
            inner = v[1:-1].strip()
            sec[k] = [x.strip().strip('"') for x in inner.split(",") if x.strip()] if inner else []
        else:
            try:
                sec[k] = int(v) if "." not in v else float(v)
            except ValueError:
                sec[k] = v
    return root


def probe_git_provenance(repo_root: Path) -> Dict[str, Any]:
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_root), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        )
        return {"git_commit": rev, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "release-source", "git_dirty": False}


def collect_hwmon_sensors(hwmon_root: Path) -> Dict[str, Any]:
    """Read coretemp-class hwmon sensors. pwmN files only; pwmN_enable must not crash."""
    sensors: Dict[str, Any] = {}
    if not hwmon_root.is_dir():
        return sensors
    for d in sorted(hwmon_root.iterdir()):
        name = read_first_line(d / "name")
        if not name:
            continue
        if name in ("coretemp", "k10temp", "x86_pkg_temp", "dell_smm"):
            entry: Dict[str, Any] = {}
            for tf in sorted(d.glob("temp*_input")):
                val = read_first_line(tf)
                if val.lstrip("-").isdigit():
                    entry[tf.name] = round(int(val) / 1000.0, 2)
            for pf in sorted(d.glob("pwm*")):
                if re.fullmatch(r"pwm\d+", pf.name):
                    val = read_first_line(pf)
                    if val.isdigit():
                        entry[pf.name] = int(val)
            for ff in sorted(d.glob("fan*_input")):
                val = read_first_line(ff)
                if val.isdigit():
                    entry[ff.name] = int(val)
            sensors[name] = entry
    return sensors


def snapshot_os_telemetry() -> Dict[str, Any]:
    """Capture unprivileged swap counters, THP/AnonHugePages, governor/EPP, throttle count, and sensors."""
    snap: Dict[str, Any] = {
        "os": sys.platform,
        "kernel": f"{platform.system()} {platform.release()}",
        "governor": "unknown",
        "epp": "unknown",
        "thp_enabled_raw": "unknown",
        "microcode": "unknown",
        "anon_hugepages_mib": 0.0,
        "swap_used_gib": 0.0,
        "pswpin": 0,
        "pswpout": 0,
        "package_throttle_count": 0,
        "sensors": {},
    }

    if sys.platform.startswith("linux"):
        gov = read_first_line(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"))
        if gov:
            snap["governor"] = gov
        epp = read_first_line(Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"))
        if epp:
            snap["epp"] = epp
        thp = read_first_line(Path("/sys/kernel/mm/transparent_hugepage/enabled"))
        if thp:
            snap["thp_enabled_raw"] = thp

        throt = read_first_line(Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count"))
        if throt.isdigit():
            snap["package_throttle_count"] = int(throt)

        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            kv: Dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    kv[parts[0].rstrip(":")] = int(parts[1])
            snap["anon_hugepages_mib"] = kv.get("AnonHugePages", 0) / 1024.0
            swap_used_kb = max(0, kv.get("SwapTotal", 0) - kv.get("SwapFree", 0))
            snap["swap_used_gib"] = swap_used_kb / (1024.0 * 1024.0)

        vmstat = Path("/proc/vmstat")
        if vmstat.is_file():
            for line in vmstat.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] in ("pswpin", "pswpout") and parts[1].isdigit():
                    snap[parts[0]] = int(parts[1])

        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("microcode"):
                    snap["microcode"] = line.split(":", 1)[-1].strip()
                    break

        snap["sensors"].update(collect_hwmon_sensors(Path("/sys/class/hwmon")))

    elif sys.platform == "darwin":
        snap["governor"] = "macos-managed"
        snap["thp_enabled_raw"] = "VM_FLAGS_SUPERPAGE_SIZE_2MB"
        try:
            sw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5).strip()
            m = re.search(r"used\s*=\s*([\d.]+)([MG])", sw)
            if m:
                val = float(m.group(1))
                snap["swap_used_gib"] = (val / 1024.0) if m.group(2) == "M" else val
        except Exception:
            pass

    return snap


def _parse_size_to_gib(raw: str) -> float:
    m = re.search(r"([\d.]+)\s*(GB|GiB|MB|MiB)", raw, re.IGNORECASE)
    if not m:
        return 0.0
    v = float(m.group(1))
    unit = m.group(2).upper()
    return v / 1024.0 if unit in ("MB", "MIB") else v


def probe_dimm_flex_mode() -> Dict[str, Any]:
    """Detect physical DIMM layout and Asymmetric Intel Flex Memory Mode without root."""
    out: Dict[str, Any] = {
        "mode": "unknown",
        "asymmetric_flex_mode": False,
        "channel_a_gib": 0.0,
        "channel_b_gib": 0.0,
        "effective_bw_ratio": 1.0,
        "slots": [],
        "summary": "Unprivileged DIMM slot map unavailable",
        "advisory": "",
    }

    if sys.platform == "darwin":
        try:
            raw = subprocess.check_output(
                ["system_profiler", "SPMemoryDataType", "-json"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
            sp = json.loads(raw).get("SPMemoryDataType") or []
            dimms: List[Dict[str, Any]] = []
            for item in sp:
                nested = item.get("_items") if isinstance(item, dict) else None
                candidates = nested if isinstance(nested, list) else [item]
                for d in candidates:
                    if not isinstance(d, dict):
                        continue
                    slot = str(d.get("_name", ""))
                    sz_raw = str(d.get("dimm_size", ""))
                    gib = _parse_size_to_gib(sz_raw)
                    speed = str(d.get("dimm_speed", ""))
                    dtype = str(d.get("dimm_type", ""))
                    if slot and (gib > 0 or "empty" in sz_raw.lower()):
                        dimms.append({"slot": slot, "size_gib": gib, "speed": speed, "type": dtype})
            out["slots"] = dimms
            ch_a = sum(d["size_gib"] for d in dimms if "channela" in d["slot"].lower())
            ch_b = sum(d["size_gib"] for d in dimms if "channelb" in d["slot"].lower())
            out["channel_a_gib"] = ch_a
            out["channel_b_gib"] = ch_b
            if ch_a > 0 and ch_b > 0:
                if abs(ch_a - ch_b) < 0.1:
                    out["mode"] = "Symmetric Dual-Channel"
                    out["summary"] = f"Symmetric Dual-Channel ({ch_a:.0f} + {ch_b:.0f} GiB)"
                else:
                    out["mode"] = "Asymmetric Intel Flex Memory Mode"
                    out["asymmetric_flex_mode"] = True
                    tot = ch_a + ch_b
                    hi_ch = max(ch_a, ch_b)
                    eff_ratio = tot / (2.0 * hi_ch)
                    gain_pct = ((1.0 / eff_ratio) - 1.0) * 100.0
                    out["effective_bw_ratio"] = round(eff_ratio, 4)
                    out["summary"] = f"Asymmetric Flex Mode ({ch_a:.0f} GiB ChA + {ch_b:.0f} GiB ChB -> {(eff_ratio - 1.0)*100:.1f}% cap)"
                    out["advisory"] = (
                        f"Channel imbalance ({ch_a:.0f} vs {ch_b:.0f} GiB) caps uniform DRAM reads to "
                        f"{eff_ratio * 100:.1f}% of dual-channel peak. Re-pairing DIMMs to "
                        f"{tot / 2:.0f}+{tot / 2:.0f} GiB unlocks +{gain_pct:.1f}% physical bandwidth!"
                    )
            elif (ch_a > 0) ^ (ch_b > 0):
                out["mode"] = "Single-Channel"
                out["effective_bw_ratio"] = 0.5
                out["summary"] = f"Single-Channel ({max(ch_a, ch_b):.0f} GiB populated)"
        except Exception:
            pass

    elif sys.platform.startswith("linux"):
        edac = Path("/sys/devices/system/edac/mc")
        if edac.is_dir():
            ch_totals: Dict[str, float] = {}
            slots: List[Dict[str, Any]] = []
            for dimm_dir in sorted(edac.glob("mc*/dimm*")):
                sz_mb_s = read_first_line(dimm_dir / "dimm_size") or read_first_line(dimm_dir / "size")
                loc = read_first_line(dimm_dir / "dimm_location") or dimm_dir.name
                m_num = re.search(r"(\d+)", sz_mb_s)
                gib = (float(m_num.group(1)) / 1024.0) if m_num else 0.0
                if gib > 0:
                    slots.append({"slot": loc, "size_gib": round(gib, 2)})
                    ch_m = re.search(r"(?:ch|channel|mc)\s*(\d+)", loc, re.IGNORECASE)
                    ch_key = f"ch{ch_m.group(1)}" if ch_m else loc
                    ch_totals[ch_key] = ch_totals.get(ch_key, 0.0) + gib
            if slots:
                out["slots"] = slots
                vals = list(ch_totals.values())
                if len(vals) >= 2:
                    out["channel_a_gib"], out["channel_b_gib"] = vals[0], vals[1]
                    if abs(vals[0] - vals[1]) < 0.1:
                        out["mode"] = "Symmetric Dual-Channel"
                        out["summary"] = f"Symmetric Dual-Channel ({vals[0]:.0f} + {vals[1]:.0f} GiB)"
                    else:
                        out["mode"] = "Asymmetric Intel Flex Memory Mode"
                        out["asymmetric_flex_mode"] = True
                        eff_ratio = (vals[0] + vals[1]) / (2.0 * max(vals[0], vals[1]))
                        out["effective_bw_ratio"] = round(eff_ratio, 4)
                        out["summary"] = f"Asymmetric Flex Mode ({vals[0]:.0f} + {vals[1]:.0f} GiB)"

    return out


def parse_tune_stdout(stdout: str) -> Dict[str, Any]:
    points: List[Dict[str, Any]] = []
    stream_re = re.compile(
        r"^\s*([0-9]+P(?:\+[0-9]+E|\s+\(noTHP\))?)\s+"
        r"read=\s*([\d.]+)\s+nt_triad=\s*([\d.]+)\s+triad=\s*([\d.]+)\s+copy=\s*([\d.]+)\s+GB/s"
        r"(?:\s+temp=([-\d.]+)C)?"
    )
    pe_re = re.compile(r"P:E FMA:\s+P=([\d.]+)\s+GFLOP/s,\s+E=([\d.]+)\s+GFLOP/s,\s+ratio=([\d.]+)x")
    pe_info: Dict[str, float] = {}

    for line in stdout.splitlines():
        m = stream_re.match(line)
        if m:
            points.append(
                {
                    "label": m.group(1).strip(),
                    "read_gbps": float(m.group(2)),
                    "nt_triad_gbps": float(m.group(3)),
                    "triad_gbps": float(m.group(4)),
                    "copy_gbps": float(m.group(5)),
                    "temp_c": float(m.group(6)) if m.group(6) else -1.0,
                }
            )
            continue
        pm = pe_re.search(line)
        if pm:
            pe_info = {
                "p_gflops": float(pm.group(1)),
                "e_gflops": float(pm.group(2)),
                "ratio": float(pm.group(3)),
            }

    peak_copy = max((p["copy_gbps"] for p in points if "(noTHP)" not in p["label"]), default=0.0)
    return {"stream_points": points, "peak_copy_gbps": peak_copy, "pe_fma": pe_info}


def parse_bench_stdout(stdout: str) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "correctness_passed": "[OK] Sub-4-bit kernel correctness gate passed" in stdout,
        "sub4_shootout": [],
        "cold_moe_ring": [],
        "gfni_vs_avx2": {"wins": 0, "total": 0},
        "ssm_recurrence": [],
        "write_free_gdn": [],
        "cold_expert_union": [],
        "start_temp_c": -1.0,
        "end_temp_c": -1.0,
    }

    cur_shape = ""
    shape_re = re.compile(r"^\s*\[(.+?)\]\s*$")
    sub4_re = re.compile(
        r"^\s*(KQ4_R4|KQ3_GFNI|KQ2_GFNI|KQ3_64|KQ2_128S|KVQ4D)\s+"
        r"(avx2-fma|gfni-vnni|scalar)\s+"
        r"([\d.]+)\s+ms\s+([\d.]+)\s+GB/s\s+\(\s*([\d.]+)%\s+roof\)\s+([\d.]+)\s+GOPS"
    )
    ring_re = re.compile(
        r"^\s*(KQ4_R4|KQ3_64|KVQ4D|KQ2_128S)\s+(avx2-fma|gfni-vnni|scalar)\s+"
        r"ring=\s*([\d.]+)\s+MiB\s+([\d.]+)\s+ms/step\s+([\d.]+)\s+GB/s\s+\(\s*([\d.]+)%\s+roof\)\s+"
        r"est_28L=\s*([\d.]+)\s+t/s"
    )
    ssm_hdr_re = re.compile(r"^\s*(Mamba-2|Gated DeltaNet)\s+\((.+?)\):")
    ssm_row_re = re.compile(r"^\s*(Unfused.+?|Fused.+?)\s*:\s*([\d.]+)\s+us/layer(?:\s+\(([\d.]+)x faster\))?")
    wf_re = re.compile(
        r"^\s*GDN\s+32x128x128\s+B=(\d+):\s+full-clone=([\d.]+)\s+us\s+\(([\d.]+)\s+MiB\)\s+\|\s+"
        r"write-free verify=([\d.]+)\s+us\s+\(([\d.]+)\s+KiB"
    )
    union_re = re.compile(r"^\s*(B=\d+.+?)\s*:\s*([\d.]+)\s+ms\s+\(([\d.]+)x")

    cur_ssm = ""
    for line in stdout.splitlines():
        if line.startswith("Start pkg temp:"):
            m = re.search(r"([-\d.]+)\s+C", line)
            if m:
                res["start_temp_c"] = float(m.group(1))
        elif line.startswith("End pkg temp:"):
            m = re.search(r"([-\d.]+)\s+C", line)
            if m:
                res["end_temp_c"] = float(m.group(1))

        sm = shape_re.match(line)
        if sm:
            cur_shape = sm.group(1)
            continue

        m2 = sub4_re.match(line)
        if m2:
            res["sub4_shootout"].append(
                {
                    "shape": cur_shape,
                    "format": m2.group(1),
                    "backend": m2.group(2),
                    "ms": float(m2.group(3)),
                    "gbps": float(m2.group(4)),
                    "pct_roof": float(m2.group(5)),
                    "gops": float(m2.group(6)),
                }
            )
            continue

        mr = ring_re.match(line)
        if mr:
            res["cold_moe_ring"].append(
                {
                    "format": mr.group(1),
                    "backend": mr.group(2),
                    "ring_mib": float(mr.group(3)),
                    "step_ms": float(mr.group(4)),
                    "gbps": float(mr.group(5)),
                    "pct_roof": float(mr.group(6)),
                    "est_28l_tps": float(mr.group(7)),
                }
            )
            continue

        sh = ssm_hdr_re.match(line)
        if sh:
            cur_ssm = sh.group(1)
            continue

        sr = ssm_row_re.match(line)
        if sr and cur_ssm:
            res["ssm_recurrence"].append(
                {
                    "kernel": cur_ssm,
                    "variant": sr.group(1).strip(),
                    "us_per_layer": float(sr.group(2)),
                    "speedup_x": float(sr.group(3)) if sr.group(3) else 1.0,
                }
            )
            continue

        wf = wf_re.match(line)
        if wf:
            clone_us = float(wf.group(2))
            clone_mib = float(wf.group(3))
            wf_us = float(wf.group(4))
            ring_kib = float(wf.group(5))
            res["write_free_gdn"].append(
                {
                    "batch_b": int(wf.group(1)),
                    "full_clone_us": clone_us,
                    "full_clone_mib": clone_mib,
                    "write_free_us": wf_us,
                    "ring_kib": ring_kib,
                    "speedup_x": round(clone_us / max(1e-9, wf_us), 2),
                    "size_reduction_x": round((clone_mib * 1024.0) / max(1e-9, ring_kib), 1),
                }
            )
            continue

        un = union_re.match(line)
        if un:
            res["cold_expert_union"].append(
                {"regime": un.group(1).strip(), "ms": float(un.group(2)), "ratio_vs_t1": float(un.group(3))}
            )

    # Tally GFNI+VNNI vs AVX2+FMA head-to-head wins across sub4 (24) + cold ring (4) = 28 pairs
    pairs: Dict[Tuple[str, str], Dict[str, float]] = {}
    for row in res["sub4_shootout"]:
        pairs.setdefault(("sub4:" + row["shape"], row["format"]), {})[row["backend"]] = row["gbps"]
    for row in res["cold_moe_ring"]:
        pairs.setdefault(("ring", row["format"]), {})[row["backend"]] = row["gbps"]

    wins, total = 0, 0
    for backends in pairs.values():
        if "gfni-vnni" in backends and "avx2-fma" in backends:
            total += 1
            if backends["gfni-vnni"] > backends["avx2-fma"]:
                wins += 1
    res["gfni_vs_avx2"] = {"wins": wins, "total": total}
    return res


def parse_dualbus_stdout(stdout: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ov = re.search(r"Overlap:\s+([\d.]+)%", stdout)
    sg = re.search(r"Solo GPU:\s+([\d.]+)\s+chunks/s.+?ITL p50/p95\s+([\d.]+)/([\d.]+)\s+ms", stdout)
    sc = re.search(r"Solo CPU:\s+([\d.]+)\s+chunks/s.+?ITL p50/p95\s+([\d.]+)/([\d.]+)\s+ms", stdout)
    cg = re.search(r"Concurrent GPU:\s+([\d.]+)\s+chunks/s\s+\(([+-]?[\d.]+)%\s+vs solo,\s+ITL p50/p95\s+([\d.]+)/([\d.]+)\s+ms", stdout)
    cc = re.search(r"Concurrent CPU:\s+([\d.]+)\s+chunks/s\s+\(([+-]?[\d.]+)%\s+vs solo,\s+ITL p50/p95\s+([\d.]+)/([\d.]+)\s+ms", stdout)
    if ov and sg and sc and cg and cc:
        solo_gpu = float(sg.group(1))
        conc_gpu = float(cg.group(1))
        conc_cpu = float(cc.group(1))
        out = {
            "rate_unit": "chunks/s",
            "overlap_pct": float(ov.group(1)),
            "solo_gpu_tps": solo_gpu,
            "solo_cpu_tps": float(sc.group(1)),
            "conc_gpu_tps": conc_gpu,
            "conc_cpu_tps": conc_cpu,
            "gpu_delta_pct": float(cg.group(2)),
            "cpu_delta_pct": float(cc.group(2)),
            "combined_tps": round(conc_gpu + conc_cpu, 2),
            "net_gain_tps": round((conc_gpu + conc_cpu) - solo_gpu, 2),
            "gpu_itl_p50_p95_ms": [float(cg.group(3)), float(cg.group(4))],
            "cpu_itl_p50_p95_ms": [float(cc.group(3)), float(cc.group(4))],
        }
    return out


def render_reddit_markdown(rep: Dict[str, Any]) -> str:
    h = rep["host"]
    hw = rep["hardware"]
    pm = rep["power_memory"]
    dm = rep["dimm_topology"]
    st = rep["trueline_stream"]
    eb = rep["engine_bench"]
    ac = rep["anticheat"]

    lines: List[str] = [
        f'### UsualKettle v1.0 TrueLine Benchmark — `{h["cpu_model"]}` (`{h["hostname"]}`)',
        "",
        f'> **Anti-Cheat Status:** `{ac["status"]}` | **Seal:** `{ac["seal_sha256"][:16]}` | '
        f'**Commit:** `{rep["provenance"]["git_commit"]}`',
        f'> - **Topology & ISA:** `{hw["physical_p_cores"]}P + {hw["physical_e_cores"]}E` (`{hw["logical_threads"]}T`), '
        f'Tier `{rep["kernels"]["tier"]}`, On-Die SRAM **`{hw["total_on_die_sram_mib"]:.2f} MiB`** (`L3 {hw["l3_total_mib"]:.2f} MiB`)',
        f'> - **Governor / THP / RAPL:** `gov={pm["governor"]}` (`epp={pm["epp"]}`), `thp={pm["thp_mode"]}` '
        f'(`AnonHugePages {pm["anon_hugepages_post_mib"]:.0f} MiB`), `PL1/PL2={pm["rapl_pl1_watts"]}/{pm["rapl_pl2_watts"]} W`',
        f'> - **DIMM / Flex-Mode Fingerprint:** {dm["summary"]}',
        f'> - **Zero-Swap & Thermals:** `swap_delta={pm["swap_delta_gib"]:+.3f} GiB` (`pswpout_delta={pm["pswpout_delta"]}`), '
        f'`peak_temp={st["peak_temp_c"]:.1f}°C`, `pkg_throttle_delta={pm["throttle_delta"]}`',
    ]
    if dm.get("advisory"):
        lines.append(f'> - **Hardware Discovery:** {dm["advisory"]}')
    lines.append("")

    # Table 1: STREAM Roofline
    lines.extend(
        [
            "#### 1. TrueLine DRAM Roofline (`>= 2×` On-Die SRAM)",
            "| Metric | Measured | Notes |",
            "|---|---:|---|",
            f'| **STREAM Pure Read** | **{st["peak_read_gbps"]:.2f} GB/s** | Matches `B=1` LLM weight streaming (zero RFO writes) |',
            f'| **STREAM NT-Triad** | **{st["peak_triad_nt_gbps"]:.2f} GB/s** | Non-temporal streaming stores (`_mm256_stream_pd`) |',
            f'| **STREAM Triad / Copy** | **{st["peak_dram_gbps"]:.2f} / {st["peak_copy_gbps"]:.2f} GB/s** | THP delta: `{st["thp_speedup_pct"]:+.2f}%` |',
            f'| **Optimal Decode Knee** | `{rep["scheduler"]["decode_threads"]}T` (`{rep["scheduler"]["decode_cpu_mask"]}`) | Barrier: `{rep["scheduler"]["barrier"]}` (`{rep["scheduler"]["spin_pause_ns"]:.1f} ns`), P:E FMA `{st["p_to_e_compute_ratio"]:.2f}×` |',
            "",
        ]
    )

    # Table 2: Cold 128-Expert MoE Ring
    if eb.get("cold_moe_ring"):
        gw = eb["gfni_vs_avx2"]
        win_note = f' (`GFNI+VNNI` beat `AVX2` **{gw["wins"]}/{gw["total"]}** times)' if gw["total"] > 0 else ""
        lines.extend(
            [
                f"#### 2. DRAM-Cold 128-Expert MoE Ring (`128 × 1856 × 2688`, Zero Cache Reuse){win_note}",
                "| Quant Format | Backend | Ring Size (vs SRAM) | Step Latency | Realized BW | % Read Roof | Est. 28L MoE |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        sram = max(0.1, float(hw["total_on_die_sram_mib"]))
        for r in eb["cold_moe_ring"]:
            mult = r["ring_mib"] / sram
            lines.append(
                f'| `{r["format"]}` | `{r["backend"]}` | `{r["ring_mib"]:.1f} MiB` (`{mult:.1f}×`) | '
                f'`{r["step_ms"]:.2f} ms` | **{r["gbps"]:.2f} GB/s** | **{r["pct_roof"]:.2f}%** | **{r["est_28l_tps"]:.2f} tok/s** |'
            )
        lines.append("")

    # Table 3: SSM & Write-Free GDN
    if eb.get("ssm_recurrence") or eb.get("write_free_gdn"):
        lines.extend(
            [
                "#### 3. 1-Pass Fused SSM & Write-Free Speculative Gated DeltaNet",
                "| Kernel / Benchmark | Result | Speedup / Footprint Gain |",
                "|---|---:|---:|",
            ]
        )
        for s in eb.get("ssm_recurrence", []):
            if s["speedup_x"] > 1.0:
                lines.append(f'| `{s["kernel"]}` — {s["variant"]} | `{s["us_per_layer"]:.1f} µs/layer` | **{s["speedup_x"]:.2f}× faster** |')
        for w in eb.get("write_free_gdn", []):
            lines.append(
                f'| Write-Free GDN Tree Verify (`32×128×128`, `B={w["batch_b"]}`) | '
                f'`{w["write_free_us"]:.1f} µs` vs `{w["full_clone_us"]:.1f} µs` | '
                f'**{w["speedup_x"]:.2f}× faster & {w["size_reduction_x"]:.0f}× smaller** (`{w["ring_kib"]:.0f} KiB` vs `{w["full_clone_mib"]:.1f} MiB`) |'
            )
        lines.append("")

    # Table 4: Optional Dual-Bus SSE
    db = rep.get("dualbus_sse") or {}
    if "overlap_pct" in db:
        lines.extend(
            [
                f'#### 4. Dual-Bus Matched-Window SSE Coexistence (`{db["overlap_pct"]:.1f}%` Active Overlap)',
                "| Stream | Solo chunks/s | Concurrent chunks/s | Delta | ITL p50 / p95 |",
                "|---|---:|---:|---:|---:|",
                f'| **GPU** | `{db["solo_gpu_tps"]:.2f}` | **{db["conc_gpu_tps"]:.2f}** | `{db["gpu_delta_pct"]:+.2f}%` | `{db["gpu_itl_p50_p95_ms"][0]:.1f} / {db["gpu_itl_p50_p95_ms"][1]:.1f} ms` |',
                f'| **CPU** | `{db["solo_cpu_tps"]:.2f}` | **{db["conc_cpu_tps"]:.2f}** | `{db["cpu_delta_pct"]:+.2f}%` | `{db["cpu_itl_p50_p95_ms"][0]:.1f} / {db["cpu_itl_p50_p95_ms"][1]:.1f} ms` |',
                f'| **Combined Net** | `{db["solo_gpu_tps"]:.2f}` | **{db["combined_tps"]:.2f}** | **`{db["net_gain_tps"]:+.2f} chunks/s`** | See telemetry checks |',
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run TrueLine v1.0 anti-cheat benchmark suite.")
    ap.add_argument("--build-dir", default="build", help="CMake build directory containing kettle-tune & kettle-bench")
    ap.add_argument("--out-json", default="report.json", help="Output JSON report path")
    ap.add_argument("--out-md", default="REDDIT_TABLE.md", help="Output Reddit/HN Markdown table path")
    thermal_default = 78.0
    ap.add_argument("--thermal-abort", type=float, default=thermal_default, help="Package temperature abort limit in C (default 78, max 80)")
    ap.add_argument("--min-overlap-pct", type=float, default=95.0, help="Minimum matched SSE overlap when --with-dualbus is set")
    ap.add_argument("--quick", action="store_true", help="Smoke test mode (tagged SMOKE_TEST, not for leaderboard)")
    ap.add_argument("--skip-bench", action="store_true", help="Run kettle-tune only (skip kettle-bench)")
    ap.add_argument("--with-dualbus", action="store_true", help="Run the live dual-bus probe in an exclusive window")
    ap.add_argument("--gpu-url")
    ap.add_argument("--cpu-url")
    ap.add_argument("--gpu-model")
    ap.add_argument("--cpu-model")
    ap.add_argument("--dualbus-window-s", type=float, default=12.0)
    args = ap.parse_args()
    if not 0 < args.thermal_abort <= 80 or not 95 <= args.min_overlap_pct <= 100:
        ap.error("Thermal cutoff must be in (0,80] C and overlap in [95,100] percent")
    if args.with_dualbus:
        if args.quick or args.skip_bench or not 1 <= args.dualbus_window_s <= 120:
            ap.error("Live overlap measurement requires a full run and a window of 1 to 120 seconds")
        if not all([args.gpu_url, args.cpu_url, args.gpu_model, args.cpu_model]):
            ap.error("--with-dualbus requires both URLs and both model IDs")
        if args.gpu_model == args.cpu_model or args.gpu_url.rstrip("/") == args.cpu_url.rstrip("/"):
            ap.error("Expected distinct CPU and GPU services")
        from evaluation.live_guard import inspect_endpoint
        inspect_endpoint(args.gpu_url, args.gpu_model)
        inspect_endpoint(args.cpu_url, args.cpu_model)

    repo_root = Path(__file__).resolve().parent.parent
    build_dir = Path(args.build_dir)
    tune_bin = build_dir / "kettle-tune"
    bench_bin = build_dir / "kettle-bench"

    if not tune_bin.is_file():
        print(f"[ERROR] {tune_bin} not found. Build first: cmake -B {build_dir} -DCMAKE_BUILD_TYPE=Release && cmake --build {build_dir} -j", file=sys.stderr)
        return 1

    print("=== TrueLine v1.0 Anti-Cheat Suite: Pre-Flight Telemetry Snapshot ===")
    pre_snap = snapshot_os_telemetry()
    if args.with_dualbus or not args.quick:
        if sys.platform.startswith("linux"):
            from kettle_cli import read_linux_package_temp_c
            package_c, _ = read_linux_package_temp_c()
            if not 0 < package_c < args.thermal_abort or pre_snap["swap_used_gib"] != 0:
                ap.error("Cannot start a measured run with missing or hot CPU telemetry or swap in use")
    dimm_info = probe_dimm_flex_mode()
    prov = probe_git_provenance(repo_root)
    prov["kettle_tune_sha256"] = sha256_file(tune_bin)
    if bench_bin.is_file():
        prov["kettle_bench_sha256"] = sha256_file(bench_bin)

    with tempfile.TemporaryDirectory(prefix="kettle_trueline_") as tmpd:
        toml_out = Path(tmpd) / "kettle.toml"
        tune_cmd = [str(tune_bin), "--out", str(toml_out), "--thermal-abort", f"{args.thermal_abort:.1f}"]
        if args.quick:
            tune_cmd.append("--quick")

        print(f"\n[1/3] Running: {' '.join(tune_cmd)}")
        tune_proc = subprocess.run(tune_cmd, text=True, capture_output=True)
        sys.stdout.write(tune_proc.stdout)
        if tune_proc.returncode != 0:
            sys.stderr.write(tune_proc.stderr)
            print(f"[ERROR] kettle-tune exited with code {tune_proc.returncode}", file=sys.stderr)
            return tune_proc.returncode

        cfg = parse_flat_toml(toml_out.read_text(encoding="utf-8"))
        tune_parsed = parse_tune_stdout(tune_proc.stdout)

    tl_sec = cfg.get("trueline") or {}
    hw_sec = cfg.get("hardware") or {}
    peak_ref_gbps = float(tl_sec.get("peak_read_gbps") or tl_sec.get("peak_dram_gbps") or 37.27)
    pe_ratio = float(tl_sec.get("p_to_e_compute_ratio") or 1.98)

    bench_parsed: Dict[str, Any] = {}
    if not args.skip_bench and bench_bin.is_file():
        bench_cmd = [
            str(bench_bin),
            "--peak-gbps",
            f"{peak_ref_gbps:.2f}",
            "--pe-ratio",
            f"{pe_ratio:.2f}",
            "--thermal-abort",
            f"{args.thermal_abort:.1f}",
        ]
        print(f"\n[2/3] Running: {' '.join(bench_cmd)}")
        bench_proc = subprocess.run(bench_cmd, text=True, capture_output=True)
        sys.stdout.write(bench_proc.stdout)
        if bench_proc.returncode != 0:
            sys.stderr.write(bench_proc.stderr)
            print(f"[ERROR] kettle-bench exited with code {bench_proc.returncode}", file=sys.stderr)
            return bench_proc.returncode
        bench_parsed = parse_bench_stdout(bench_proc.stdout)

    dualbus_parsed: Dict[str, Any] = {}
    if args.with_dualbus:
        if sys.platform.startswith("linux"):
            package_c, _ = read_linux_package_temp_c()
            if not 0 < package_c < args.thermal_abort or snapshot_os_telemetry()["swap_used_gib"] != 0:
                ap.error("Host no longer ready for dual-bus load")
        inspect_endpoint(args.gpu_url, args.gpu_model)
        inspect_endpoint(args.cpu_url, args.cpu_model)
        db_cmd = [
            sys.executable,
            str(repo_root / "tools" / "bench_dualbus.py"),
            "--gpu-url",
            args.gpu_url,
            "--cpu-url",
            args.cpu_url,
            "--measure-window-s",
            f"{args.dualbus_window_s:.1f}",
        ]
        print(f"\n[3/3] Running: {' '.join(db_cmd)}")
        db_proc = subprocess.run(db_cmd, text=True, capture_output=True)
        sys.stdout.write(db_proc.stdout)
        if db_proc.returncode == 0:
            dualbus_parsed = parse_dualbus_stdout(db_proc.stdout)
        else:
            sys.stderr.write(db_proc.stderr)

    post_snap = snapshot_os_telemetry()

    # Anti-Cheat Verification Rules
    sram_mib = float(hw_sec.get("total_on_die_sram_mib", 0.0))
    min_ring_mib = min((r["ring_mib"] for r in bench_parsed.get("cold_moe_ring", [])), default=0.0)
    sram_bypass_ok = sram_mib > 0 and min_ring_mib >= 2.0 * sram_mib
    pswpout_delta = int(post_snap["pswpout"]) - int(pre_snap["pswpout"])
    swap_delta_gib = round(float(post_snap["swap_used_gib"]) - float(pre_snap["swap_used_gib"]), 4)
    zero_swap_ok = (pswpout_delta == 0 and pre_snap["pswpin"] == post_snap["pswpin"]
                    and pre_snap["swap_used_gib"] == post_snap["swap_used_gib"] == 0)
    throttle_delta = int(post_snap["package_throttle_count"]) - int(pre_snap["package_throttle_count"])
    peak_temp_c = max(
        float(tl_sec.get("peak_observed_temp_c", -1.0)),
        float(bench_parsed.get("start_temp_c", -1.0)),
        float(bench_parsed.get("end_temp_c", -1.0)),
    )

    thermal_ok = (not bool((cfg.get("meta") or {}).get("thermal_aborted", False))
                  and throttle_delta == 0 and 0 < peak_temp_c < args.thermal_abort)
    corr_ok = not args.skip_bench and bool(bench_parsed.get("correctness_passed", False))
    overlap_pct = dualbus_parsed.get("overlap_pct")
    if args.with_dualbus:
        overlap_ok = type(overlap_pct) in (int, float) and args.min_overlap_pct <= overlap_pct <= 100
    else:
        overlap_ok = True

    checks = {
        "full_benchmark_mode": not args.quick,
        "sub4_correctness_gate": corr_ok,
        "cold_ring_exceeds_2x_sram": sram_bypass_ok,
        "zero_swap_contamination": zero_swap_ok,
        "zero_thermal_throttling": thermal_ok,
        "dualbus_overlap_gate": overlap_ok,
    }
    if args.quick:
        ac_status = "SMOKE_TEST_NOT_FOR_LEADERBOARD"
    elif all(checks.values()):
        ac_status = "VERIFIED_TRUELINE_V1"
    else:
        ac_status = "UNVERIFIED_CHECK_WARNINGS"

    report: Dict[str, Any] = {
        "schema_version": "trueline-suite-v1.0",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": prov,
        "host": {
            "hostname": (cfg.get("meta") or {}).get("hostname", platform.node()),
            "os": hw_sec.get("os", sys.platform),
            "kernel": pre_snap["kernel"],
            "arch": hw_sec.get("arch", platform.machine()),
            "cpu_model": hw_sec.get("cpu_model", platform.processor()),
            "microcode": pre_snap["microcode"],
        },
        "hardware": hw_sec,
        "dimm_topology": dimm_info,
        "power_memory": {
            "governor": hw_sec.get("governor", pre_snap["governor"]),
            "epp": pre_snap["epp"],
            "thp_mode": hw_sec.get("thp_mode", pre_snap["thp_enabled_raw"]),
            "thp_enabled_raw": pre_snap["thp_enabled_raw"],
            "anon_hugepages_pre_mib": round(float(pre_snap["anon_hugepages_mib"]), 1),
            "anon_hugepages_post_mib": round(float(post_snap["anon_hugepages_mib"]), 1),
            "rapl_pl1_watts": hw_sec.get("rapl_pl1_watts", -1.0),
            "rapl_pl2_watts": hw_sec.get("rapl_pl2_watts", -1.0),
            "swap_pre_gib": round(float(pre_snap["swap_used_gib"]), 4),
            "swap_post_gib": round(float(post_snap["swap_used_gib"]), 4),
            "swap_delta_gib": swap_delta_gib,
            "pswpin_delta": int(post_snap["pswpin"]) - int(pre_snap["pswpin"]),
            "pswpout_delta": pswpout_delta,
            "throttle_delta": throttle_delta,
            "sensors_post": post_snap["sensors"],
        },
        "trueline_stream": {
            "peak_read_gbps": float(tl_sec.get("peak_read_gbps", 0.0)),
            "peak_triad_nt_gbps": float(tl_sec.get("peak_triad_nt_gbps", 0.0)),
            "peak_dram_gbps": float(tl_sec.get("peak_dram_gbps", 0.0)),
            "peak_copy_gbps": float(tune_parsed.get("peak_copy_gbps", 0.0)),
            "thp_speedup_pct": float(tl_sec.get("thp_speedup_pct", 0.0)),
            "p_to_e_compute_ratio": float(tl_sec.get("p_to_e_compute_ratio", 1.0)),
            "pe_fma": tune_parsed.get("pe_fma", {}),
            "peak_temp_c": peak_temp_c,
            "points": tune_parsed.get("stream_points", []),
        },
        "scheduler": cfg.get("scheduler") or {},
        "kernels": cfg.get("kernels") or {},
        "coexistence": cfg.get("coexistence") or {},
        "engine_bench": bench_parsed,
        "dualbus_sse": dualbus_parsed,
        "anticheat": {
            "status": ac_status,
            "checks": checks,
            "seal_sha256": "",
        },
    }

    canonical = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["anticheat"]["seal_sha256"] = hashlib.sha256(canonical).hexdigest()

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_text = render_reddit_markdown(report)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    print(f"\n[OK] Wrote TrueLine JSON report: {out_json} (seal {report['anticheat']['seal_sha256'][:16]})")
    print(f"[OK] Wrote Reddit/HN scorecard: {out_md}")
    return 0 if (args.quick and not args.with_dualbus) or all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
