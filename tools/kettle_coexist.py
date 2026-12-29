#!/usr/bin/env python3
"""Monitor one Linux CPU Kettle and a single NVIDIA board.

Never writes hardware settings. Only the Kettle unit can receive a runtime
CPU quota. See docs/COEXIST.md for measured quantities and recovery.
"""
import argparse
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

UNIT = "usualkettle.service"
STATUS = Path("/run/kettle-coexist/status.json")
CGROUP = Path("/sys/fs/cgroup/system.slice") / UNIT
RAPL = Path("/sys/class/powercap/intel-rapl:0")
QUOTAS = ("", "400%", "150%", "15%")
GPU_FIELDS = ("power.draw.instant", "power.draw.average", "power.limit",
              "power.default_limit", "temperature.gpu",
              "clocks_event_reasons.hw_power_brake_slowdown",
              "clocks_event_reasons.hw_thermal_slowdown",
              "clocks_event_reasons.sw_thermal_slowdown",
              "clocks_event_reasons_counters.hw_power_brake_slowdown",
              "clocks_event_reasons_counters.hw_thermal_slowdown",
              "clocks_event_reasons_counters.sw_thermal_slowdown",
              "clocks_event_reasons.sw_power_cap", "clocks.gr", "fan.speed")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def number(text, lo, hi):
    n = float(text)
    check(math.isfinite(n) and lo <= n <= hi, "invalid sensor value")
    return n


def board(csv):
    values = [v.strip() for v in csv.strip().split(",")]
    check(len(values) == 14 and all(v in ("Active", "Not Active")
                                   for v in values[5:8] + values[11:12]), "invalid GPU telemetry")
    instant, average, cap, default = [number(v, 0.1, 1500) for v in values[:4]]
    return dict(gpu_w=instant, gpu_avg_w=average, gpu_limit_w=cap,
                gpu_default_w=default, gpu_c=number(values[4], 1, 130),
                brake=values[5] == "Active", thermal="Active" in values[6:8],
                hw_thermal=values[6] == "Active", sw_thermal=values[7] == "Active",
                brake_us=int(values[8]), hw_thermal_us=int(values[9]),
                sw_thermal_us=int(values[10]), sw_cap=values[11] == "Active",
                graphics_mhz=values[12], fan_pct=values[13])


def package(previous, current, modulus):
    dt = current[0] - previous[0]
    check(0.05 <= dt <= 2.5 and modulus > 0, "invalid RAPL interval")
    check(all(0 <= item[1] <= modulus for item in (previous, current)),
          "invalid RAPL reading")
    uj = (current[1] - previous[1]) % modulus
    return round(number(uj / dt / 1e6, 0.05, 800), 2)


def energy():
    return time.monotonic(), int((RAPL / "energy_uj").read_text())


def temperatures(require_dell):
    temps = {}
    for folder in Path("/sys/class/hwmon").glob("hwmon*"):
        name = (folder / "name").read_text().strip()
        if name not in ("coretemp", "dell_smm"):
            continue
        for label in folder.glob("temp*_label"):
            tag = label.read_text().strip()
            if (name, tag) in (("coretemp", "Package id 0"), ("dell_smm", "CPU")):
                src = label.with_name(label.name.replace("_label", "_input"))
                temps[name] = number(src.read_text(), 1000, 130000) / 1000
    check("coretemp" in temps and (not require_dell or "dell_smm" in temps),
          "missing CPU temperature")
    return temps


def query_gpu():
    return board(subprocess.check_output(
        ["/usr/bin/nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
         "--format=csv,noheader,nounits"], timeout=1.4, text=True))


def confirm_transition(row):
    """Recheck an isolated SW flag on a cool, falling load. Keep the raw flag."""
    if (not row["sw_thermal"] or row["hw_thermal"] or row["brake"]
            or row["gpu_c"] >= 70 or row["gpu_w"] >= row["gpu_limit_w"] * 0.5
            or row["gpu_avg_w"] <= row["gpu_w"]):
        return
    time.sleep(0.08)
    other = query_gpu()
    row["recheck"] = other
    if (not other["thermal"] and not other["brake"] and other["gpu_c"] < 70
            and other["gpu_limit_w"] == row["gpu_limit_w"]
            and all(row[k] == other[k] for k in ("brake_us", "hw_thermal_us", "sw_thermal_us"))):
        row["sw_cleared_on_recheck"] = True


def sensors(prev, dell):
    row = query_gpu()
    now = energy()
    check((RAPL / "name").read_text().strip() == "package-0", "RAPL package")
    watts = package(prev, now, int((RAPL / "max_energy_range_uj").read_text()))
    temps = temperatures(dell)
    mem = {line.split(":")[0]: int(line.split()[1])
           for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith(("SwapTotal:", "SwapFree:", "MemAvailable:"))}
    row.update(cpu_c=max(temps.values()), sources_c=temps, cpu_w=watts,
               component_w=round(watts + max(row["gpu_w"], row["gpu_avg_w"]), 2),
               mem_mib=mem["MemAvailable"] // 1024,
               swap_total_mib=mem["SwapTotal"] / 1024,
               swap_mib=(mem["SwapTotal"] - mem["SwapFree"]) / 1024)
    return now, row


def demand(row, cutoff):
    """Do not count normal GPU power limiting as an electrical fault."""
    c, g, w = row["cpu_c"], row["gpu_c"], row["component_w"]
    if (row["brake"] or row.get("counter_alarm")
            or (row["thermal"] and not row.get("sw_cleared_on_recheck"))):
        return 3, "GPU brake or thermal alarm"
    if c >= cutoff or g >= 83 or w >= 800 or row["mem_mib"] < 1536:
        return 3, "emergency"
    if c >= cutoff - 1 or g >= 82 or w >= 775 or row["mem_mib"] < 2560:
        return 2, "critical"
    if c >= cutoff - 3 or g >= 80 or w >= 750 or row["mem_mib"] < 3072 or row["swap_mib"]:
        return 1, "near limit"
    return 0, "normal"


class Guard:
    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.level = 0
        self.cool_since = None

    def update(self, row, now):
        if row is None:
            self.level, self.cool_since = 3, None
            return "sensor fault"
        requested, reason = demand(row, self.cutoff)
        if requested >= self.level:
            self.level, self.cool_since = requested, None
            return reason
        cool = (row["cpu_c"] <= self.cutoff - 7 and row["gpu_c"] <= 77
                and row["component_w"] <= 700 and row["mem_mib"] >= 3584
                and not row["swap_mib"])
        if cool:
            if self.cool_since is None:
                self.cool_since = now
            if now - self.cool_since >= 8:
                self.level, self.cool_since = max(0, self.level - 1), None
        else:
            self.cool_since = None
        return "cooldown" if self.level else "normal"


def running():
    state = subprocess.check_output(
        ["/usr/bin/systemctl", "show", "-p", "ActiveState", "--value", UNIT],
        timeout=2, text=True).strip()
    return state in ("active", "activating", "reloading")


def applied():
    try:
        quota, period = (CGROUP / "cpu.max").read_text().split()
    except FileNotFoundError:
        return None
    if quota == "max":
        return 0
    for level, value in enumerate(QUOTAS[1:], 1):
        if abs(int(quota) / int(period) - int(value[:-1]) / 100) < 0.001:
            return level
    return -1


def set_level(level):
    subprocess.run(["/usr/bin/systemctl", "set-property", "--runtime", UNIT,
                    "CPUQuota=" + QUOTAS[level],
                    "CPUQuotaPeriodSec=" + ("20ms" if level else "")],
                   check=True, timeout=3)


def save(row):
    temp = STATUS.with_suffix(".tmp")
    temp.write_text(json.dumps(row, allow_nan=False) + "\n")
    temp.replace(STATUS)


def notify():
    path = os.environ.get("NOTIFY_SOCKET")
    if path:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.sendto(b"WATCHDOG=1", "\0" + path[1:] if path.startswith("@") else path)


def healthy(row, level):
    return bool(row and level == 0 and row["mem_mib"] >= 3584
                and not row["swap_total_mib"] and row["gpu_limit_w"] <= row["gpu_default_w"]
                and row["component_w"] < 750)


def run(args):
    guard = Guard(args.cutoff)
    prev, last, counters = None, None, None
    if not args.sample:
        former = applied()
        if former is not None and former > 0:
            guard.level = former
    while True:
        tick = time.monotonic()
        try:
            if prev is None:
                prev = energy()
                time.sleep(0.3)
            prev, row = sensors(prev, args.require_dell)
            current = (row["brake_us"], row["hw_thermal_us"], row["sw_thermal_us"])
            check(all(v >= 0 for v in current), "invalid GPU counters")
            row["counter_alarm"] = bool(counters and any(b > a for a, b in zip(counters, current)))
            counters = current
            if (not row["counter_alarm"] and row["cpu_c"] < args.cutoff - 3
                    and row["component_w"] < 700 and row["mem_mib"] >= 3584):
                confirm_transition(row)
        except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
            prev, row = None, None
            detail = str(error)[:180]
        reason = guard.update(row, time.monotonic())
        status = dict(row if row else {"error": detail}, reason=reason,
                      level=guard.level, ts=time.time(), cutoff_c=args.cutoff)
        if args.sample:
            print(json.dumps(status))
            return int(not healthy(row, guard.level))
        actual = applied()
        if actual is None and running():
            set_level(3)
            actual = applied()
            guard.level = 3
            guard.cool_since = None
            check(actual == 3 or not running(), "missing CPU controller")
        if actual == -1:
            reason = status["reason"] = "unmanaged CPU quota"
        elif actual is not None and actual != guard.level:
            set_level(guard.level)
            actual = applied()
            check(actual in (None, guard.level), "quota readback mismatch")
        status["test_ok"] = actual == guard.level and healthy(row, guard.level)
        status["level"] = guard.level
        status["quota"] = ("unmanaged" if actual == -1 else QUOTAS[guard.level] or "max")
        status["present"] = actual is not None
        save(status)
        if (guard.level, reason, actual) != last or status.get("recheck"):
            print(json.dumps(status), flush=True)
            last = (guard.level, reason, actual)
        notify()
        time.sleep(max(0.1, 0.5 - (time.monotonic() - tick)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cutoff", type=int, choices=[80, 85], default=80)
    p.add_argument("--require-dell", action="store_true")
    p.add_argument("--sample", action="store_true", help="one read only sample")
    p.add_argument("--fail-safe", action="store_true", help="systemd failure hook")
    opts = p.parse_args()
    if opts.fail_safe:
        if os.getenv("SERVICE_RESULT") != "success" and applied() != -1 and running():
            set_level(3)
    else:
        raise SystemExit(run(opts))
