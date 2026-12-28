#!/usr/bin/env python3
"""Read-only memory gate for two systemd services on a Linux cgroup v2 host.

Run with permission to read both main processes' environments and I/O counters.
Uses no inference endpoints. CPU activity is a proxy, never proof of decoding.
Exit 0 means both samples passed, 1 means unsafe or unverifiable, 2 means bad options.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import time


PROC = Path("/proc")
CGROUP = Path("/sys/fs/cgroup")
MIB = 1024 * 1024


class CheckFailed(Exception):
    """Only constant, public-safe diagnostic codes belong here."""


class PublicParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes rejected values, including arbitrary paths.
        self.exit(2, "Invalid options. See --help for limits.\n")


def require(condition, code):
    if not condition:
        raise CheckFailed(code)


def number(raw):
    require(re.fullmatch(r"[0-9]{1,20}", raw), "invalid_counter")
    return int(raw)


def counters(path, keys, unit="", optional=()):
    found = {}
    for line in path.read_text(encoding="ascii").splitlines():
        parts = line.split()
        if parts and parts[0] in keys + optional:
            require(parts[0] not in found and len(parts) >= 2 and
                    parts[2:] == ([unit] if unit else []), "invalid_counter")
            found[parts[0]] = number(parts[1])
    require(all(key in found for key in keys), "missing_counter")
    return found


def service(unit):
    props = "ActiveState,SubState,MainPID,ControlGroup,InvocationID"
    result = subprocess.run(
        ["systemctl", "show", "--no-pager", "--property=" + props, "--", unit],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        timeout=5, check=True,
    )
    values = dict(line.split("=", 1) for line in result.stdout.splitlines())
    require(values["ActiveState"] == "active" and values["SubState"] == "running",
            "not_running")
    pid, group = values["MainPID"], values["ControlGroup"]
    require(number(pid) > 1 and group.startswith("/") and
            all(part not in ("", ".", "..") for part in group[1:].split("/")),
            "invalid_service")
    require(re.fullmatch("[a-fA-F0-9]{32}", values["InvocationID"]) and
            int(values["InvocationID"], 16), "invalid_invocation")
    process = PROC / pid
    # comm in proc stat is parenthesized and may itself contain spaces or ')'.
    fields = (process / "stat").read_bytes().rsplit(b") ", 1)[1].split()
    require(fields[0] not in (b"X", b"Z"), "dead_process")
    start = number(fields[19].decode("ascii"))  # field 22, after PID and comm
    require(b"0::" + group.encode() in (process / "cgroup").read_bytes().splitlines(),
            "wrong_cgroup")
    return process, CGROUP / group[1:], start, values["InvocationID"]


def environment(process, cpu, checkpoint_ceiling):
    # This profile uses environment settings only. A command-line override
    # invalidates those settings as evidence, even if /proc/environ looks safe.
    cmd = (process / "cmdline").read_bytes().split(b"\0")
    forbidden = {b"--cache-ram", b"-cram"}
    if cpu:
        forbidden.update({b"--load-mode", b"-lm", b"--mmap"})
        maps = (process / "maps").read_bytes()
        require(maps and b".gguf" not in maps.lower(), "model_mapping_unverified")
    if checkpoint_ceiling is not None:
        forbidden.update({b"--ctx-checkpoints", b"--swa-checkpoints", b"-ctxcp"})
    require(cmd[0] and all(a.partition(b"=")[0] not in forbidden for a in cmd[1:]),
            "command_override")
    wanted = {b"LLAMA_ARG_CACHE_RAM"}
    if cpu:
        wanted.add(b"LLAMA_ARG_LOAD_MODE")
    fields = {}
    if checkpoint_ceiling is not None:
        wanted.add(b"LLAMA_ARG_CTX_CHECKPOINTS")
    for item in (process / "environ").read_bytes().split(b"\0"):
        key, _, value = item.partition(b"=")
        if key in wanted:
            require(key not in fields, "ambiguous_environment")
            fields[key] = value
    require(wanted == fields.keys(), "missing_environment")
    if cpu:
        require(fields[b"LLAMA_ARG_LOAD_MODE"] == b"none", "unsafe_load_mode")
    if checkpoint_ceiling is not None:
        count = fields[b"LLAMA_ARG_CTX_CHECKPOINTS"]
        require(re.fullmatch(rb"[0-9]{1,10}", count) and int(count) <= checkpoint_ceiling,
                "checkpoint_limit")
    raw = fields[b"LLAMA_ARG_CACHE_RAM"]
    require(re.fullmatch(rb"[0-9]{1,10}", raw), "invalid_cache")
    return int(raw)


def sample(args):
    host = counters(PROC / "meminfo", ("MemAvailable:", "SwapTotal:"), "kB")
    require(host["SwapTotal:"] == 0, "host_swap_enabled")
    require(host["MemAvailable:"] >= 2048 * 1024, "low_mem_available")
    info = {"available_kib": host["MemAvailable:"]}
    for role, unit in (("gpu", args.gpu_unit), ("cpu", args.cpu_unit)):
        try:
            identity = service(unit)
            process, group = identity[:2]
            # /proc/PID/io only covers the main process in this profile.
            require((group / "cgroup.procs").read_text().split() == [process.name],
                    "unexpected_workers")
            for field in ("memory.swap.max", "memory.swap.current"):
                require((group / field).read_text().strip() == "0", field + "_nonzero")
            events = counters(group / "memory.events", ("oom", "oom_kill"), optional=("oom_group_kill",))
            require(not any(events.values()), "oom_recorded")
            cache = environment(process, role == "cpu", args.checkpoint_ceiling)
            require(cache <= args.cache_ceiling_mib, "cache_above_ceiling")
            if role == "cpu":
                info["refaults"] = counters(group / "memory.stat", ("workingset_refault_file",))["workingset_refault_file"]
                info["reads"] = counters(process / "io", ("read_bytes:",))["read_bytes:"]
                info["cpu_usec"] = counters(group / "cpu.stat", ("usage_usec",))["usage_usec"]
                info["at"] = time.monotonic()
            require(service(unit) == identity, "restarted")
            info[role] = identity
            info[role + "_cache_mib"] = cache
        except CheckFailed as exc:
            raise CheckFailed(role + "_" + str(exc)) from None
        except (OSError, subprocess.SubprocessError, KeyError, IndexError, ValueError):
            raise CheckFailed(role + "_unreadable") from None
    require(info["cpu"][1] != info["gpu"][1], "shared_cgroup")
    return info


def check(args):
    first = sample(args)
    time.sleep(args.interval)
    last = sample(args)
    for role in ("gpu", "cpu"):
        require(first[role] == last[role], role + "_restarted")
        require(first[role + "_cache_mib"] == last[role + "_cache_mib"], "configuration_changed")
    elapsed = last["at"] - first["at"]
    require(math.isfinite(elapsed) and elapsed > 0, "invalid_window")

    def rate(key):
        delta = last[key] - first[key]
        require(delta >= 0, "counter_reset")
        return delta / elapsed

    refaults = rate("refaults")
    reads = rate("reads") / MIB
    cpu_pct = rate("cpu_usec") / 10000
    failures = []
    if refaults > args.max_refaults_per_sec:
        failures.append("cpu_file_refault_rate")
    if reads > args.max_read_mib_per_sec:
        failures.append("cpu_read_rate")
    return dict(ok=not failures, failures=failures, interval_s=round(elapsed, 3),
                min_available_mib=min(first["available_kib"], last["available_kib"]) // 1024,
                gpu_cache_mib=last["gpu_cache_mib"], cpu_cache_mib=last["cpu_cache_mib"],
                swap_disabled=True, oom_events=0, cpu_load_mode="none",
                file_refaults_per_sec=round(refaults, 2), read_mib_per_sec=round(reads, 3),
                cpu_pct_one_core=round(cpu_pct, 2),
                activity="cpu_active" if cpu_pct >= 10 else "low_cpu_activity")


def main(argv=None):
    parser = PublicParser(prog="kettle_memory_check.py", description=__doc__, allow_abbrev=False,
                          formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--gpu-unit", default="glimmer.service", help="GPU systemd unit")
    parser.add_argument("--cpu-unit", default="usualkettle.service", help="CPU systemd unit")
    parser.add_argument("--checkpoint-ceiling", type=int, help="require an explicit upper bound per slot")
    parser.add_argument("--interval", type=float, default=5.0, help="seconds between samples")
    parser.add_argument("--cache-ceiling-mib", type=int, default=1024, help="cache cap per service, 0 requires disabled caching")
    parser.add_argument("--max-refaults-per-sec", type=float, default=1024.0, help="CPU cgroup file refault ceiling")
    parser.add_argument("--max-read-mib-per-sec", type=float, default=16.0, help="CPU main process read ceiling")
    parser.add_argument("--json", action="store_true", help="emit one JSON object")
    args = parser.parse_args(argv)
    if ((args.checkpoint_ceiling is not None and args.checkpoint_ceiling < 0)
            or not 0 < args.interval <= 300 or not 0 <= args.cache_ceiling_mib <= 1024
            or any(not math.isfinite(n) or n < 0 for n in (args.max_refaults_per_sec, args.max_read_mib_per_sec))
            or any(not re.fullmatch(r"[A-Za-z0-9_@.-]+\.service", u) for u in (args.gpu_unit, args.cpu_unit))):
        parser.error("invalid unit, interval or limit")
    try:
        report = check(args)
    except CheckFailed as exc:
        report = {"ok": False, "failures": [str(exc)]}
    except (OSError, ValueError):
        report = {"ok": False, "failures": ["host_unreadable"]}
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print("PASS" if report["ok"] else "FAIL", *report["failures"],
              *(f"{k}={v}" for k, v in report.items() if k not in ("ok", "failures")))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
