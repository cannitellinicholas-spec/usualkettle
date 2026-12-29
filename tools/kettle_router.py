#!/usr/bin/env python3
"""UsualKettle Dual-Slot OpenAI SSE Router (:18080/v1) & 3-Host Tailnet Mesh.

Pairs primary GPU inference (:18081, e.g. Glimmer 1.5 30B on RTX 3090 Ti) with
an isolated Intel CPU sidecar (:18082, e.g. 3B-active MoE via kettle-serve) and
optional Tailnet mesh peers (cometlake-ddr4 i9-10900 + RTX 3090, 2020 iMac 96 GiB).

Features (100% Python stdlib, zero third-party dependencies):
  - OpenAI-compatible POST /v1/chat/completions (streaming SSE & non-streaming),
    GET /v1/models, GET /v1/health (/health), GET /metrics (Prometheus).
  - Sub-50 us task routing + sticky KV/SSM session affinity.
  - Live G_net > 0 coexistence governor polling CPU package temp (coretemp /
    AppleSMC), MemAvailable & swap delta, NVML (ctypes) + KettleGpuGateShm
    (/dev/shm/kettle_gpu_gate_v1), and rolling solo-vs-concurrent TTFT/ITL.
  - Per-slot circuit breaker & pre-first-byte transparent failover (0 drops).
  - Built-in --emit-opencode generator for OpenCode (opencode.json).
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import dataclasses
import enum
import hashlib
import http.client
import http.server
import json
import math
import mmap
import os
import platform
from pathlib import Path
import re
import socket
import struct
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants & Task / Governor Enums
# ---------------------------------------------------------------------------

KETTLE_SHM_PATH = "/dev/shm/kettle_gpu_gate_v1"
KETTLE_SHM_NAME = b"/kettle_gpu_gate_v1"
KETTLE_SHM_MAGIC = 0x4B4554544C474154  # "KETTLGAT" (include/kettle/gpu_quiet_gate.hpp)

VIRTUAL_MODELS = (
    "kettle/auto",
    "kettle/fast-gpu",
    "kettle/sidecar-cpu",
    "kettle/mesh-cpu",
    "kettle/long-ctx",
    "kettle/dual-verify",
)


class TaskClass(str, enum.Enum):
    PRIMARY_CODING = "primary_coding"
    DEEP_REASONING = "deep_reasoning"
    LONG_DIFF = "long_diff"
    DISTILL_STDOUT = "distill_stdout"
    REPO_EXPLORE = "repo_explore"
    CHAT_TITLE = "chat_title"
    COMPACTION = "compaction"
    JSON_EXTRACT = "json_extract"
    FAST_DRAFT = "fast_draft"


SIDECAR_TASK_CLASSES = frozenset({
    TaskClass.DISTILL_STDOUT,
    TaskClass.REPO_EXPLORE,
    TaskClass.CHAT_TITLE,
    TaskClass.COMPACTION,
    TaskClass.JSON_EXTRACT,
    TaskClass.FAST_DRAFT,
})


class GovernorState(int, enum.Enum):
    COEXIST_FULL = 0
    COEXIST_THROTTLED = 1
    GPU_IDLE_ONLY = 2
    SHED_TO_MESH = 3
    SHED_TO_GPU = 4


class CircuitState(int, enum.Enum):
    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


# ---------------------------------------------------------------------------
# Minimal TOML Loader (reads kettle.toml presets on Python 3.8-3.13+)
# ---------------------------------------------------------------------------

def load_kettle_toml(path: str) -> Dict[str, str]:
    """Flat section.key parser matching src/serve/main.cpp parse_simple_toml()."""
    out: Dict[str, str] = {}
    if not path or not os.path.isfile(path):
        return out
    section = ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            in_q = False
            clean_chars: List[str] = []
            for ch in raw:
                if ch == '"':
                    in_q = not in_q
                if ch == "#" and not in_q:
                    break
                clean_chars.append(ch)
            line = "".join(clean_chars).strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip()
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            val = v.strip()
            if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
                val = val[1:-1]
            out[f"{section}.{k.strip()}"] = val
    return out


# ---------------------------------------------------------------------------
# Zero-Fork Hardware Sensors (Linux sysfs/procfs/NVML/SHM + macOS SMC/sysctl)
# ---------------------------------------------------------------------------

class _SmcVers(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint8), ("minor", ctypes.c_uint8), ("build", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8), ("release", ctypes.c_uint16),
    ]


class _SmcPLimit(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint16), ("length", ctypes.c_uint16),
        ("cpu", ctypes.c_uint32), ("gpu", ctypes.c_uint32), ("mem", ctypes.c_uint32),
    ]


class _SmcKeyInfo(ctypes.Structure):
    _fields_ = [
        ("dataSize", ctypes.c_uint32), ("dataType", ctypes.c_uint32),
        ("dataAttributes", ctypes.c_uint8),
    ]


class _SmcKeyData(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_uint32), ("vers", _SmcVers), ("pLimitData", _SmcPLimit),
        ("keyInfo", _SmcKeyInfo), ("result", ctypes.c_uint8), ("status", ctypes.c_uint8),
        ("data8", ctypes.c_uint8), ("pad0", ctypes.c_uint8), ("data32", ctypes.c_uint32),
        ("bytes", ctypes.c_uint8 * 32),
    ]


def _smc_fourcc(s: str) -> int:
    b = s.encode("ascii")
    return (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3]


class _AppleSmcReader:
    """Zero-root, zero-fork persistent AppleSMC reader via IOKit ctypes."""

    _KERNEL_INDEX_SMC = 2
    _SMC_CMD_READ_KEYINFO = 9
    _SMC_CMD_READ_BYTES = 5
    _TYPE_SP78 = _smc_fourcc("sp78")
    _TYPE_FLT = _smc_fourcc("flt ")

    def __init__(self, libc: Any) -> None:
        self._iokit: Any = None
        self._conn = ctypes.c_uint(0)
        self._key_info_cache: Dict[str, Tuple[int, int]] = {}
        try:
            iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
            iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
            iokit.IOServiceMatching.restype = ctypes.c_void_p
            iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint, ctypes.c_void_p]
            iokit.IOServiceGetMatchingService.restype = ctypes.c_uint
            iokit.IOServiceOpen.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
            iokit.IOServiceOpen.restype = ctypes.c_int
            iokit.IOServiceClose.argtypes = [ctypes.c_uint]
            iokit.IOServiceClose.restype = ctypes.c_int
            iokit.IOObjectRelease.argtypes = [ctypes.c_uint]
            iokit.IOObjectRelease.restype = ctypes.c_int
            iokit.IOConnectCallStructMethod.argtypes = [
                ctypes.c_uint, ctypes.c_uint,
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ]
            iokit.IOConnectCallStructMethod.restype = ctypes.c_int

            svc = iokit.IOServiceGetMatchingService(0, iokit.IOServiceMatching(b"AppleSMC"))
            if not svc:
                return
            libc.mach_task_self.restype = ctypes.c_uint
            conn = ctypes.c_uint(0)
            kr = iokit.IOServiceOpen(svc, libc.mach_task_self(), 0, ctypes.byref(conn))
            iokit.IOObjectRelease(svc)
            if kr == 0 and conn.value:
                self._iokit = iokit
                self._conn = conn
        except Exception:
            self._iokit = None

    @property
    def available(self) -> bool:
        return self._iokit is not None and bool(self._conn.value)

    def read(self, key: str) -> float:
        if not self.available:
            return -1.0
        try:
            kcode = _smc_fourcc(key)
            inp = _SmcKeyData()
            out = _SmcKeyData()
            out_sz = ctypes.c_size_t(ctypes.sizeof(_SmcKeyData))

            cached = self._key_info_cache.get(key)
            if cached is None:
                inp.key = kcode
                inp.data8 = self._SMC_CMD_READ_KEYINFO
                kr = self._iokit.IOConnectCallStructMethod(
                    self._conn, self._KERNEL_INDEX_SMC,
                    ctypes.byref(inp), ctypes.sizeof(inp),
                    ctypes.byref(out), ctypes.byref(out_sz),
                )
                if kr != 0 or out.result != 0:
                    return -1.0
                dsize = int(out.keyInfo.dataSize)
                dtype = int(out.keyInfo.dataType)
                if dsize == 0 or dsize > 32:
                    return -1.0
                self._key_info_cache[key] = (dsize, dtype)
            else:
                dsize, dtype = cached

            inp = _SmcKeyData()
            out = _SmcKeyData()
            out_sz = ctypes.c_size_t(ctypes.sizeof(_SmcKeyData))
            inp.key = kcode
            inp.keyInfo.dataSize = dsize
            inp.data8 = self._SMC_CMD_READ_BYTES
            kr = self._iokit.IOConnectCallStructMethod(
                self._conn, self._KERNEL_INDEX_SMC,
                ctypes.byref(inp), ctypes.sizeof(inp),
                ctypes.byref(out), ctypes.byref(out_sz),
            )
            if kr != 0 or out.result != 0:
                return -1.0
            raw = bytes(out.bytes[:dsize])
            if dtype == self._TYPE_SP78 and dsize == 2:
                val = struct.unpack(">h", raw)[0]
                return val / 256.0
            if dtype == self._TYPE_FLT and dsize == 4:
                return struct.unpack("<f", raw)[0]
            return -1.0
        except Exception:
            return -1.0

    def read_snapshot(self) -> Dict[str, float]:
        if not self.available:
            return {}
        return {k: self.read(k) for k in ("TCXc", "TG0D", "TG1D", "PCTR", "PGTR", "PZ0G", "F0Ac", "F0Mx")}


class _VmStatistics64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


class HardwareSensors:
    """Zero-subprocess hardware prober for Linux (raptorlake-ddr4/cometlake-ddr4) & macOS (iMac)."""

    def __init__(self) -> None:
        self._os = platform.system().lower()
        self._temp_path: Optional[str] = self._discover_linux_temp_path()
        self._cpu_inputs = self._linux_cpu_inputs() if self._os == "linux" else []
        self._nvml: Any = None
        self._nvml_handle: Any = None
        self._init_nvml()
        self._libc: Any = None
        self._smc: Optional[_AppleSmcReader] = None
        if self._os == "darwin":
            try:
                self._libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                self._libc.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
                self._libc.shm_open.restype = ctypes.c_int
                self._libc.mach_host_self.restype = ctypes.c_uint
                self._libc.host_statistics64.argtypes = [
                    ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                ]
                self._libc.host_statistics64.restype = ctypes.c_int
                self._smc = _AppleSmcReader(self._libc)
            except Exception:
                self._libc = None
                self._smc = None
        self._shm_fd: Optional[int] = None
        self._shm_mm: Optional[mmap.mmap] = None
        self._last_shm_epochs: int = 0
        self._init_kettle_shm()
        _, self.startup_swap_mib = self.read_mem_and_swap()

    @staticmethod
    def _linux_cpu_inputs(root: Path = Path("/sys/class/hwmon")) -> List[Path]:
        # Package and firmware CPU sensors can disagree substantially with ACPI zones.
        result = []
        for path in root.glob("hwmon*/temp*_label"):
            try:
                driver = (path.parent / "name").read_text().strip()
                label = path.read_text().strip()
                if ((driver == "coretemp" and label.startswith("Package id ")) or
                        (driver == "dell_smm" and label == "CPU") or
                        (driver in ("k10temp", "zenpower") and label in ("Tctl", "Tdie"))):
                    result.append(path.with_name(path.name.replace("_label", "_input")))
            except OSError:
                continue
        return result

    def _discover_linux_temp_path(self) -> Optional[str]:
        if self._os != "linux":
            return None
        hwmon_root = "/sys/class/hwmon"
        fallback: Optional[str] = None
        if os.path.isdir(hwmon_root):
            for entry in sorted(os.listdir(hwmon_root)):
                base = os.path.join(hwmon_root, entry)
                name_p = os.path.join(base, "name")
                if not os.path.isfile(name_p):
                    continue
                try:
                    hname = open(name_p, "r").read().strip()
                except OSError:
                    continue
                if hname not in ("coretemp", "k10temp", "zenpower"):
                    continue
                for idx in range(1, 17):
                    inp = os.path.join(base, f"temp{idx}_input")
                    lbl = os.path.join(base, f"temp{idx}_label")
                    if not os.path.isfile(inp):
                        continue
                    if fallback is None:
                        fallback = inp
                    if os.path.isfile(lbl):
                        try:
                            ltxt = open(lbl, "r").read().strip()
                            if "Package" in ltxt or "Tctl" in ltxt or "Tdie" in ltxt:
                                return inp
                        except OSError:
                            pass
        therm_root = "/sys/class/thermal"
        if os.path.isdir(therm_root):
            for entry in sorted(os.listdir(therm_root)):
                base = os.path.join(therm_root, entry)
                tp = os.path.join(base, "type")
                vp = os.path.join(base, "temp")
                if os.path.isfile(tp) and os.path.isfile(vp):
                    try:
                        if open(tp, "r").read().strip() == "x86_pkg_temp":
                            return vp
                    except OSError:
                        pass
        return fallback

    def _init_nvml(self) -> None:
        if self._os != "linux":
            return
        for soname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                lib = ctypes.CDLL(soname)
                if lib.nvmlInit_v2() == 0:
                    handle = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(0), ctypes.byref(handle)) == 0:
                        self._nvml = lib
                        self._nvml_handle = handle
                        return
            except Exception:
                continue

    def _init_kettle_shm(self) -> None:
        fd = -1
        try:
            if self._os == "darwin" and self._libc is not None:
                fd = int(self._libc.shm_open(KETTLE_SHM_NAME, os.O_RDONLY, 0))
                if fd < 0:
                    return
                st = os.fstat(fd)
                if st.st_size < 256:
                    os.close(fd)
                    return
            else:
                if not os.path.exists(KETTLE_SHM_PATH):
                    return
                fd = os.open(KETTLE_SHM_PATH, os.O_RDONLY)
            mm = mmap.mmap(fd, 256, mmap.MAP_SHARED, mmap.PROT_READ)
            magic, _ = struct.unpack_from("<QQ", mm, 0)
            if magic == KETTLE_SHM_MAGIC:
                self._shm_fd = fd
                self._shm_mm = mm
            else:
                mm.close()
                os.close(fd)
        except OSError:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def read_smc_snapshot(self) -> Dict[str, float]:
        if self._smc is not None and self._smc.available:
            return self._smc.read_snapshot()
        return {}

    def read_cpu_temp_c(self) -> float:
        if self._smc is not None and self._smc.available:
            t = self._smc.read("TCXc")
            if 10.0 < t < 130.0:
                return t
        if self._cpu_inputs:
            try:
                temps = [int(path.read_text()) / 1000.0 for path in self._cpu_inputs]
                return max(temps) if all(10.0 <= t <= 130.0 for t in temps) else -1.0
            except (OSError, ValueError, OverflowError):
                return -1.0
        if self._temp_path:
            try:
                with open(self._temp_path, "r") as f:
                    return int(f.read().strip()) / 1000.0
            except (OSError, ValueError):
                return -1.0
        return -1.0

    def read_mem_and_swap(self) -> Tuple[float, float]:
        """Returns (mem_available_gib, swap_used_mib)."""
        if self._os == "linux" and os.path.isfile("/proc/meminfo"):
            vals: Dict[str, int] = {}
            try:
                with open("/proc/meminfo", "r") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 2:
                            vals[parts[0].rstrip(":")] = int(parts[1])
                if not {"MemAvailable", "SwapTotal", "SwapFree"} <= vals.keys() or not (
                        0 <= vals["SwapFree"] <= vals["SwapTotal"]):
                    return -1.0, -1.0
                avail_gib = vals.get("MemAvailable", 0) / (1024.0 * 1024.0)
                swap_mib = max(0.0, (vals.get("SwapTotal", 0) - vals.get("SwapFree", 0)) / 1024.0)
                return avail_gib, swap_mib
            except (OSError, ValueError, OverflowError):
                return -1.0, -1.0
        if self._os == "darwin" and self._libc is not None:
            avail_gib = -1.0
            swap_mib = 0.0
            try:
                # HOST_VM_INFO64 = 4
                vm = _VmStatistics64()
                count = ctypes.c_uint(ctypes.sizeof(vm) // ctypes.sizeof(ctypes.c_uint32))
                kr = self._libc.host_statistics64(
                    self._libc.mach_host_self(), 4, ctypes.byref(vm), ctypes.byref(count)
                )
                if kr == 0:
                    avail_pages = (
                        int(vm.free_count)
                        + int(vm.inactive_count)
                        + int(vm.speculative_count)
                        + int(vm.purgeable_count)
                    )
                    avail_gib = (avail_pages * 4096.0) / (1024.0 ** 3)
            except Exception:
                pass
            try:
                # struct xsw_usage { u_int64_t xsu_total, xsu_avail, xsu_used; ... }
                buf = ctypes.create_string_buffer(32)
                sz = ctypes.c_size_t(32)
                if self._libc.sysctlbyname(b"vm.swapusage", buf, ctypes.byref(sz), None, 0) == 0:
                    _, _, used_b = struct.unpack_from("<QQQ", buf.raw, 0)
                    swap_mib = used_b / (1024.0 * 1024.0)
            except Exception:
                pass
            return avail_gib, swap_mib
        return -1.0, 0.0

    def read_gpu_telemetry(self) -> Tuple[float, float, bool]:
        """Returns (gpu_util_pct, gpu_power_w, shm_cuda_gate_active)."""
        util_pct = -1.0
        power_w = -1.0
        if self._nvml is not None and self._nvml_handle is not None:
            class _NvmlUtil(ctypes.Structure):
                _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]
            u = _NvmlUtil()
            if self._nvml.nvmlDeviceGetUtilizationRates(self._nvml_handle, ctypes.byref(u)) == 0:
                util_pct = float(u.gpu)
            mw = ctypes.c_uint(0)
            if self._nvml.nvmlDeviceGetPowerUsage(self._nvml_handle, ctypes.byref(mw)) == 0:
                power_w = mw.value / 1000.0

        shm_active = False
        if self._shm_mm is not None:
            try:
                epochs = struct.unpack_from("<Q", self._shm_mm, 128)[0]
                if epochs != self._last_shm_epochs:
                    shm_active = True
                    self._last_shm_epochs = epochs
            except struct.error:
                pass
        else:
            self._init_kettle_shm()
        return util_pct, power_w, shm_active


# ---------------------------------------------------------------------------
# Backend Slot, Connection Pool, Rolling Telemetry & Circuit Breaker
# ---------------------------------------------------------------------------

def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


class KeepAlivePool:
    """Thread-safe HTTP/1.1 connection pool with TCP_NODELAY."""

    def __init__(self, host: str, port: int, connect_timeout_s: float = 2.0) -> None:
        self.host = host
        self.port = port
        self.connect_timeout_s = connect_timeout_s
        self._idle: Deque[http.client.HTTPConnection] = collections.deque(maxlen=16)
        self._lock = threading.Lock()

    def acquire(self, read_timeout_s: float = 120.0) -> http.client.HTTPConnection:
        with self._lock:
            while self._idle:
                conn = self._idle.pop()
                if conn.sock is not None:
                    conn.sock.settimeout(read_timeout_s)
                    return conn
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.connect_timeout_s)
        conn.connect()
        if conn.sock is not None:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.sock.settimeout(read_timeout_s)
        return conn

    def release(self, conn: http.client.HTTPConnection) -> None:
        if conn.sock is None:
            return
        with self._lock:
            self._idle.append(conn)


@dataclasses.dataclass
class BackendSlot:
    slot_id: str
    base_url: str
    bus: str                  # "gpu" | "cpu"
    host_label: str           # "raptorlake-ddr4" | "cometlake-ddr4" | "imac-2020"
    is_local: bool
    max_conc: int
    solo_tps_seed: float
    max_prompt_tokens: int = 16384
    pp_tps_est: float = 140.0

    def __post_init__(self) -> None:
        raw = self.base_url.replace("http://", "").replace("https://", "").rstrip("/")
        host_port = raw.split("/")[0]
        if ":" in host_port:
            h, p_s = host_port.rsplit(":", 1)
            self.host, self.port = h, int(p_s)
        else:
            self.host, self.port = host_port, 80
        self.pool = KeepAlivePool(self.host, self.port, connect_timeout_s=1.2 if self.is_local else 2.5)
        self.lock = threading.Lock()

        # Concurrency & circuit breaker state
        self.active_requests: int = 0
        self.external_busy: bool = False
        self.drain_pending = False
        self.drain_idle_samples = 0
        self.native_model_id: str = "default"
        self.circuit_state: CircuitState = CircuitState.CLOSED
        self.consec_failures: int = 0
        self.circuit_open_until: float = 0.0
        self.open_cooldown_s: float = 10.0

        # Rolling metrics
        self.requests_ok: int = 0
        self.requests_err: int = 0
        self.tokens_generated: int = 0
        self.ttft_ms: Deque[float] = collections.deque(maxlen=64)
        self.itl_solo_ms: Deque[float] = collections.deque(maxlen=256)
        self.itl_conc_ms: Deque[float] = collections.deque(maxlen=256)
        self.ewma_solo_tps: float = self.solo_tps_seed
        self.ewma_conc_tps: float = self.solo_tps_seed
        self.has_conc_sample: bool = False

    def is_available(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        with self.lock:
            if self.circuit_state == CircuitState.OPEN:
                if t >= self.circuit_open_until:
                    self.circuit_state = CircuitState.HALF_OPEN
                    return True
                return False
            return True

    def record_success(
        self,
        ttft: Optional[float],
        itls: List[float],
        decode_tps: Optional[float],
        was_concurrent: bool,
        gen_tokens: int,
    ) -> None:
        with self.lock:
            self.consec_failures = 0
            self.circuit_state = CircuitState.CLOSED
            self.open_cooldown_s = 10.0
            self.requests_ok += 1
            self.tokens_generated += gen_tokens
            if ttft is not None and ttft > 0:
                self.ttft_ms.append(ttft)
            target_itl = self.itl_conc_ms if was_concurrent else self.itl_solo_ms
            for v in itls[-32:]:
                if 0.2 <= v <= 2000.0:
                    target_itl.append(v)
            if decode_tps is not None and decode_tps > 0.5 and gen_tokens >= 6:
                alpha = 0.20
                if was_concurrent:
                    if not self.has_conc_sample:
                        self.ewma_conc_tps = decode_tps
                        self.has_conc_sample = True
                    else:
                        self.ewma_conc_tps = (1.0 - alpha) * self.ewma_conc_tps + alpha * decode_tps
                else:
                    self.ewma_solo_tps = (1.0 - alpha) * self.ewma_solo_tps + alpha * decode_tps

    def record_failure(self, failure_threshold: int = 2) -> None:
        with self.lock:
            self.requests_err += 1
            self.consec_failures += 1
            if self.consec_failures >= failure_threshold or self.circuit_state == CircuitState.HALF_OPEN:
                self.circuit_state = CircuitState.OPEN
                self.circuit_open_until = time.monotonic() + self.open_cooldown_s
                self.open_cooldown_s = min(60.0, self.open_cooldown_s * 1.5)


# ---------------------------------------------------------------------------
# Smart Task Classifier
# ---------------------------------------------------------------------------

_RE_DIFF = re.compile(r"(^@@\s+-\d+|^\+\+\+\s+[ab]/|^<<<<<<<\s)", re.MULTILINE)
_RE_STDOUT = re.compile(
    r"(Traceback \(most recent call last\)|FAILED\s+\S+::|CMake Error|error TS\d+:|"
    r"ninja: build stopped|cargo test|ctest --test-dir|=== FAILURES ===|exit code [1-9])",
    re.IGNORECASE,
)
_RE_TITLE = re.compile(
    r"(generate a (short |concise |3-6 word )?title|conversation title|session title|commit subject line)",
    re.IGNORECASE,
)
_RE_COMPACT = re.compile(
    r"(context compaction|summarize the conversation so far|compacted summary|conversation summary for handoff)",
    re.IGNORECASE,
)
_RE_JSON = re.compile(r"(extract .*json|respond (only )?with valid json|structured json summary)", re.IGNORECASE)
_RE_EXPLORE_SYS = re.compile(r"(read-only (codebase )?explor|search subagent|fast explore agent)", re.IGNORECASE)

_MUTATING_TOOLS = frozenset({
    "write", "edit", "multi_edit", "patch", "apply_patch", "bash", "run_command", "create_file", "delete_file"
})
_READONLY_TOOLS = frozenset({
    "read", "read_file", "grep", "glob", "ls", "list_dir", "find", "ast_grep", "codesearch", "webfetch"
})


def estimate_tokens_from_messages(messages: List[Dict[str, Any]]) -> Tuple[int, str, str]:
    """Returns (est_prompt_tokens, system_text, recent_user_text)."""
    total_chars = 0
    sys_parts: List[str] = []
    last_user = ""
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        if isinstance(content, list):
            txt = " ".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        elif isinstance(content, str):
            txt = content
        else:
            txt = json.dumps(content)
        total_chars += len(txt) + 12
        if role in ("system", "developer"):
            sys_parts.append(txt)
        elif role == "user":
            last_user = txt
    # Code + logs average ~3.6-3.8 UTF-8 chars/token
    return max(1, int(total_chars / 3.7)), "\n".join(sys_parts), last_user


def classify_chat_request(body: Dict[str, Any]) -> Tuple[TaskClass, int, str]:
    """Deterministically classifies an OpenAI /v1/chat/completions payload in <50 us."""
    messages = body.get("messages") or []
    est_ptoks, sys_txt, user_txt = estimate_tokens_from_messages(messages)
    combined_head = f"{sys_txt[:1500]}\n{user_txt[:3000]}"
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)

    tools = body.get("tools") or []
    tool_names = set()
    for t in tools:
        fn = (t.get("function") or {}).get("name", "") if isinstance(t, dict) else ""
        if fn:
            tool_names.add(fn.lower())
    has_mutating_tools = bool(tool_names & _MUTATING_TOOLS)
    only_readonly_tools = bool(tool_names) and tool_names.issubset(_READONLY_TOOLS)

    # 1. Chat title / tiny slug generation
    if _RE_TITLE.search(combined_head) or (max_tokens <= 32 and not has_mutating_tools and est_ptoks <= 1500):
        return TaskClass.CHAT_TITLE, est_ptoks, "title_or_micro_max_tokens"

    # 2. Conversation compaction / handoff summary
    if _RE_COMPACT.search(combined_head):
        return TaskClass.COMPACTION, est_ptoks, "context_compaction_signature"

    # 3. Read-only repository explore subagent
    if only_readonly_tools or (_RE_EXPLORE_SYS.search(sys_txt) and not has_mutating_tools):
        return TaskClass.REPO_EXPLORE, est_ptoks, "readonly_explore_subagent"

    # 4. Structured JSON extraction
    resp_fmt = body.get("response_format")
    is_json_fmt = isinstance(resp_fmt, dict) and resp_fmt.get("type") in ("json_object", "json_schema")
    if (is_json_fmt or _RE_JSON.search(combined_head)) and not has_mutating_tools and max_tokens <= 600:
        return TaskClass.JSON_EXTRACT, est_ptoks, "structured_json_extract"

    # 5. Tool-stdout / CI / compiler log distillation
    if _RE_STDOUT.search(user_txt) and not has_mutating_tools and max_tokens <= 512:
        return TaskClass.DISTILL_STDOUT, est_ptoks, "tool_stdout_distillation"

    # 6. Long unified diffs / multi-file code edits -> Primary GPU
    if _RE_DIFF.search(user_txt) or est_ptoks > 3072:
        return TaskClass.LONG_DIFF, est_ptoks, "long_diff_or_large_context"

    # 7. Deep reasoning / planning -> Primary GPU
    if body.get("reasoning_effort") or max_tokens >= 768:
        return TaskClass.DEEP_REASONING, est_ptoks, "reasoning_or_long_generation"

    # 8. Fast auxiliary draft when no mutating coding tools are attached
    if not has_mutating_tools and est_ptoks <= 600 and max_tokens <= 160:
        return TaskClass.FAST_DRAFT, est_ptoks, "short_auxiliary_draft"

    return TaskClass.PRIMARY_CODING, est_ptoks, "primary_coding_agent"


# ---------------------------------------------------------------------------
# Live G_net > 0 Coexistence Governor & Mesh Router Core
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class GovernorConfig:
    thermal_soft_c: float = 74.0
    thermal_shed_c: float = 76.0       # 2 C below raptorlake-ddr4 thermal_abort_c=78 C
    thermal_recover_c: float = 72.0
    swap_shed_mib: float = 64.0
    swap_recover_mib: float = 32.0
    strict_zero_swap: bool = False     # If True, check absolute swap > 64 MiB instead of delta
    min_mem_avail_gib: float = 1.50
    max_gpu_slowdown_pct: float = 1.7  # Max tolerated concurrent GPU tok/s dip
    max_gpu_itl_p95_ms: float = 12.5   # Solo Glimmer 1.5 is ~9.93 ms/tok
    gpu_prefill_power_w: float = 310.0
    poll_interval_s: float = 0.5
    upshift_cooldown_s: float = 10.0
    reprobe_interval_s: float = 60.0
    sidecar_prompt_cap_full: int = 1200
    sidecar_prompt_cap_throttled: int = 512
    # Permit stricter admission and response checks independently of legacy behavior.
    strict_coexistence: bool = False
    host_thermal_limit_c: float = 0.0
    thermal_lockout_file: str = ""
    enable_sidecar_output_guard: bool = False
    telemetry_max_age_s: float = 2.0
    recovery_clean_samples: int = 3
    enforce_observed_linux_slots: bool = True
    check_slot_occupancy: bool = True
    strict_sidecar_contract: bool = False


def _max_non_fmt_char_run(text: str) -> Tuple[int, str]:
    """Returns (max_consecutive_run, char) for non-formatting codepoints (avoids Italian FP)."""
    fmt_chars = frozenset(" \t\r\n-=_*#.|0123456789")
    best_run = 0
    best_ch = ""
    cur_run = 0
    prev = ""
    for ch in text:
        if ch in fmt_chars:
            cur_run = 0
            prev = ""
            continue
        if ch == prev:
            cur_run += 1
        else:
            prev = ch
            cur_run = 1
        if cur_run > best_run:
            best_run = cur_run
            best_ch = ch
    return best_run, best_ch


# Guarded CPU responses are held until complete. This has a deliberate latency
# cost but means a truncated tool call cannot reach a client as a success.
MAX_GUARDED_BYTES = 4 * 1024 * 1024


def _strict_json(text: str) -> Any:
    def no_constant(_: str) -> None:
        raise ValueError("nonfinite")

    def unique(pairs: list) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate")
            result[key] = value
        return result

    obj = json.loads(text, parse_constant=no_constant, object_pairs_hook=unique)
    # Also catch unpaired escaped surrogates and overflowing float exponents.
    json.dumps(obj, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return obj


def _check_sidecar_output_guard(content_txt: str, expects_json: bool) -> str:
    run, char = _max_non_fmt_char_run(content_txt)
    if run >= 32:
        return f"corrupt_char_run_U+{ord(char):04X}_x{run}"
    if expects_json:
        try:
            _strict_json(content_txt)
        except (ValueError, RecursionError):
            return "malformed_json_output"
    return ""


# Optional UK-233 / UK-236 request contract. No remote references or tool execution.
def _contract_type(value: Any) -> str:
    return {dict: "object", list: "array", str: "string", bool: "boolean",
            int: "integer", float: "number", type(None): "null"}[type(value)]


class _SidecarContract:
    """Compile a bounded subset of JSON Schema once, before dispatch."""

    def __init__(self, request: dict):
        self.remaining = 1024
        self.tools = {}
        self.reply = None
        self.parallel = request.get("parallel_tool_calls", True)
        if type(self.parallel) is not bool or "functions" in request or "function_call" in request:
            raise ValueError("unsupported_tool_settings")
        tools = request.get("tools", [])
        if not isinstance(tools, list) or len(tools) > 128:
            raise ValueError("invalid_tool_list")
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ValueError("unsupported_tool_type")
            fn = tool.get("function")
            if not isinstance(fn, dict):
                raise ValueError("invalid_tool_definition")
            name = fn.get("name")
            if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) or name in self.tools:
                raise ValueError("invalid_tool_name")
            # OpenAI function definitions without parameters describe a no-argument tool.
            schema = fn.get("parameters", {"type": "object", "additionalProperties": False})
            if not isinstance(schema, dict) or schema.get("type") != "object":
                raise ValueError("invalid_tool_parameters")
            self.tools[name] = self._compile(schema)

        choice = request.get("tool_choice", "auto" if self.tools else "none")
        self.forced = None
        if isinstance(choice, dict):
            fn = choice.get("function")
            if choice.get("type") != "function" or not isinstance(fn, dict):
                raise ValueError("unsupported_tool_choice")
            self.forced = fn.get("name")
            if not isinstance(self.forced, str) or self.forced not in self.tools:
                raise ValueError("undeclared_tool_choice")
            choice = "required"
        if choice not in ("none", "required", "auto") or (choice == "required" and not self.tools):
            raise ValueError("invalid_tool_choice")
        self.choice = choice

        fmt = request.get("response_format", {"type": "text"})
        if not isinstance(fmt, dict) or fmt.get("type") not in ("text", "json_schema", "json_object"):
            raise ValueError("unsupported_response_format")
        if fmt["type"] == "json_schema":
            spec = fmt.get("json_schema")
            if not isinstance(spec, dict) or "schema" not in spec:
                raise ValueError("missing_response_schema")
            self.reply = self._compile(spec["schema"])

    def _compile(self, schema: dict, depth: int = 0):
        self.remaining -= 1
        if self.remaining < 0 or depth > 16 or not isinstance(schema, dict):
            raise ValueError("contract_complexity")
        kind = schema.get("type")
        keys = {"type", "description", "title", "enum", "const"}
        if kind == "object":
            keys.update(("properties", "required", "additionalProperties"))
        elif kind == "array":
            keys.update(("items", "minItems", "maxItems"))
        elif kind not in ("boolean", "integer", "number", "string", "null"):
            raise ValueError("unsupported_schema_type")
        if schema.keys() - keys:
            raise ValueError("unsupported_schema_keyword")

        def typed(value):
            actual = _contract_type(value)
            return actual == kind or (kind == "number" and actual == "integer")

        allowed = schema.get("enum", [])
        if "enum" in schema or "const" in schema:
            if "const" in schema:
                if "enum" in schema:
                    raise ValueError("unsupported_enum_and_const")
                allowed = [schema["const"]]
            if (kind in ("object", "array") or not isinstance(allowed, list)
                    or not 1 <= len(allowed) <= 256 or not all(map(typed, allowed))):
                raise ValueError("invalid_contract_enum")
            allowed = frozenset(allowed)

        if kind == "array":
            lo, hi = schema.get("minItems", 0), schema.get("maxItems", MAX_GUARDED_BYTES)
            if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi:
                raise ValueError("invalid_array_bounds")
            item = self._compile(schema.get("items"), depth + 1)
            return lambda v: typed(v) and lo <= len(v) <= hi and all(map(item, v))

        if kind == "object":
            props = schema.get("properties", {})
            required = schema.get("required", [])
            extra = schema.get("additionalProperties", True)
            if (not isinstance(props, dict) or type(extra) is not bool or not isinstance(required, list)
                    or not all(isinstance(key, str) and key in props for key in required)
                    or len(set(required)) != len(required)):
                raise ValueError("invalid_object_schema")
            fields = {k: self._compile(sub, depth + 1) for k, sub in props.items()}
            return lambda v: (typed(v) and all(key in v for key in required)
                              and all(fields[key](x) if key in fields else extra for key, x in v.items()))
        return lambda v: typed(v) and (not allowed or v in allowed)

    def check(self, content: str, calls: dict) -> str:
        if not calls:
            if self.choice == "required":
                return "required_tool_missing"
            if self.reply is not None and not self.reply(_strict_json(content)):
                return "response_schema_mismatch"
            return ""
        if self.choice == "none" or (not self.parallel and len(calls) > 1):
            return "unexpected_tool_calls"
        ids = set()
        for call in calls.values():
            name = "".join(call["name"])
            ident = "".join(call["id"])
            if not ident.strip() or ident in ids:
                return "invalid_tool_call_id"
            ids.add(ident)
            if name not in self.tools or (self.forced is not None and name != self.forced):
                return "undeclared_or_disallowed_tool"
            if not self.tools[name](_strict_json("".join(call["arguments"]))):
                return "tool_schema_mismatch"
        return ""


def _validate_sidecar(raw: bytes, body: dict, stream: bool,
                      contract: Optional[_SidecarContract] = None) -> str:
    """Validate OpenAI chat envelopes and tool arguments, never their truth."""
    if len(raw) > MAX_GUARDED_BYTES:
        return "sidecar_response_too_large"
    fmt = body.get("response_format") or {}
    mode = fmt.get("type") if isinstance(fmt, dict) else None
    # Keep each choice and each tool call separate, including interleaved SSE.
    choices: Dict[int, dict] = {}
    done = False
    try:
        text = raw.decode("utf-8")
        if stream:
            if not text.endswith(("\n\n", "\r\n\r\n", "\r\r")):
                return "truncated_sse"
            parts = []
            events = []
            for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
                if line.startswith(":"):
                    continue
                if not line:
                    if parts:
                        events.append("\n".join(parts))
                        parts.clear()
                elif line.startswith("data:"):
                    parts.append(line[5:].lstrip(" "))
                else:
                    return "unsupported_sse_field"
            if parts:
                return "truncated_sse"
        else:
            events = [text]
        for payload in events:
            if done:
                return "data_after_done"
            if stream and payload.strip() == "[DONE]":
                done = True
                continue
            event = _strict_json(payload)
            if not isinstance(event, dict) or "error" in event or not isinstance(event.get("choices"), list):
                return "invalid_envelope"
            if not event["choices"] and not (stream and isinstance(event.get("usage"), dict)):
                return "empty_choices"
            for item in event["choices"]:
                idx = item.get("index", 0)
                if not stream and idx in choices:
                    return "duplicate_choice"
                if type(idx) is not int or idx < 0:
                    return "invalid_choice"
                state = choices.setdefault(idx, dict(content=[], tools={}, finished=False))
                if state["finished"]:
                    return "data_after_finish"
                msg = item["delta" if stream else "message"]
                if not isinstance(msg, dict) or "function_call" in msg:
                    return "unsupported_message"
                value = msg.get("content")
                if value is not None:
                    if not isinstance(value, str):
                        return "invalid_content"
                    state["content"].append(value)
                calls = msg.get("tool_calls")
                if calls is None:
                    calls = []
                if not isinstance(calls, list):
                    return "invalid_tool_calls"
                for pos, call in enumerate(calls):
                    tool_id = call["index"] if stream else pos
                    if type(tool_id) is not int or tool_id < 0 or call.get("type", "function") != "function":
                        return "invalid_tool_index"
                    fn = call["function"]
                    tool = state["tools"].setdefault(tool_id, dict(name=[], arguments=[], id=[]))
                    if contract is not None and "id" in call:
                        if not isinstance(call["id"], str):
                            return "invalid_tool_call_id"
                        tool["id"].append(call["id"])
                    for key in ("name", "arguments"):
                        val = fn.get(key, "")
                        if not isinstance(val, str):
                            return "invalid_tool_part"
                        tool[key].append(val)
                reason = item.get("finish_reason")
                if reason is not None:
                    expected = "tool_calls" if state["tools"] else "stop"
                    if reason != expected:
                        return "incomplete_choice"
                    state["finished"] = True
        if stream and not done:
            return "missing_done"
        if not choices or sorted(choices) != list(range(len(choices))) or len(choices) != body.get("n", 1):
            return "missing_choices"
        for state in choices.values():
            if not state["finished"]:
                return "missing_finish"
            content = "".join(state["content"])
            tools = state["tools"]
            if not tools and not content.strip():
                return "empty_output"
            reason = _check_sidecar_output_guard(content, not tools and mode in ("json_schema", "json_object"))
            if reason:
                return reason
            if not tools and mode == "json_object" and not isinstance(_strict_json(content), dict):
                return "expected_json_object"
            if sorted(tools) != list(range(len(tools))):
                return "missing_tool"
            for tool in tools.values():
                if not "".join(tool["name"]).strip():
                    return "missing_tool_name"
                args = "".join(tool["arguments"])
                if not isinstance(_strict_json(args), dict):
                    return "invalid_tool_arguments"
                reason = _check_sidecar_output_guard(args, False)
                if reason:
                    return reason
            if contract is not None:
                reason = contract.check(content, tools)
                if reason:
                    return reason
    except (ValueError, RecursionError, AttributeError, TypeError, KeyError):
        return "malformed_sidecar_envelope"
    return ""


class KettleRouterCore:
    def __init__(
        self,
        slots: Dict[str, BackendSlot],
        gov_cfg: GovernorConfig,
        enable_mesh: bool = False,
    ) -> None:
        self.slots = slots
        self.cfg = gov_cfg
        self.enable_mesh = enable_mesh
        self.sensors = HardwareSensors()

        if self.cfg.strict_sidecar_contract:
            self.cfg.enable_sidecar_output_guard = True
        if gov_cfg.strict_coexistence:
            if not all(math.isfinite(v) and v >= 0 for v in (
                self.cfg.max_gpu_slowdown_pct, self.cfg.host_thermal_limit_c,
                self.cfg.thermal_shed_c, self.cfg.min_mem_avail_gib,
            )):
                raise ValueError("Invalid coexistence thresholds")
            self.cfg.enable_sidecar_output_guard = True
            self.cfg.min_mem_avail_gib = max(self.cfg.min_mem_avail_gib, 2.0)
            if self.cfg.host_thermal_limit_c == 0:
                self.cfg.host_thermal_limit_c = 80.0
            if self.cfg.max_gpu_slowdown_pct > 1.7:
                self.cfg.max_gpu_slowdown_pct = 1.7
            if self.cfg.enforce_observed_linux_slots:
                if "gpu-local" in self.slots:
                    self.slots["gpu-local"].max_conc = min(self.slots["gpu-local"].max_conc, 2)
                if "cpu-local" in self.slots:
                    self.slots["cpu-local"].max_conc = min(self.slots["cpu-local"].max_conc, 1)

        self._eval_lock = threading.Lock()
        self._lock = threading.Lock()
        if gov_cfg.strict_coexistence:
            # Startup requires a clean telemetry evaluation.
            self.state: GovernorState = GovernorState.SHED_TO_GPU
            self.state_reason: str = "init_unverified_telemetry_fail_closed"
            self.thermal_lockout_active: bool = True
            self.host_hard_lockout: bool = bool(gov_cfg.host_thermal_limit_c > 0.0)
        else:
            self.state = GovernorState.COEXIST_FULL
            self.state_reason = "init_healthy"
            self.thermal_lockout_active = False
            self.host_hard_lockout = False
        self._last_breach_ts: float = 0.0
        self._ever_breached: bool = False
        self._last_eval_ts: float = -1e9
        self._last_clean_sample_ts: float = -1e9
        self._state_epoch: int = 0
        self._clean_recovery_streak: int = 0
        self._last_reprobe_ts: float = time.monotonic() if gov_cfg.strict_coexistence else 0.0

        # Live hardware snapshot
        self.cpu_temp_c: float = -1.0
        self.gpu_edge_c: float = -1.0
        self.gpu_junc_c: float = -1.0
        self.cpu_power_w: float = -1.0
        self.rad_power_w: float = -1.0
        self.fan_rpm: float = -1.0
        self.fan_max_rpm: float = -1.0
        self.mem_avail_gib: float = -1.0
        self.swap_used_mib: float = 0.0
        self.swap_delta_mib: float = 0.0
        self.gpu_util_pct: float = -1.0
        self.gpu_power_w: float = -1.0
        self.shm_gate_active: bool = False

        # Coexistence G_net snapshot
        self.g_net_tps: float = 0.0
        self.gpu_slowdown_pct: float = 0.0

        # Sticky KV/SSM session affinity: session_key -> (slot_id, expiry_monotonic)
        self._affinity: collections.OrderedDict[str, Tuple[str, float]] = collections.OrderedDict()
        # Telemetry counters
        self.req_counts: Dict[Tuple[str, str, str], int] = collections.defaultdict(int)
        self.fallback_counts: Dict[Tuple[str, str, str], int] = collections.defaultdict(int)
        self.dual_verify_cache: collections.OrderedDict[str, str] = collections.OrderedDict()

        self._stop_evt = threading.Event()
        self._gov_thread = threading.Thread(target=self._governor_loop, name="kettle-governor", daemon=True)
        self._probe_thread = threading.Thread(target=self._health_probe_loop, name="kettle-prober", daemon=True)

    def start(self) -> None:
        self._refresh_models_once()
        self._evaluate_governor_step()
        self._gov_thread.start()
        self._probe_thread.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def has_healthy_mesh_cpu(self) -> bool:
        if not self.enable_mesh:
            return False
        for sid in ("cometlake-ddr4-cpu", "imac-cpu"):
            sl = self.slots.get(sid)
            if not sl:
                continue
            if self.cfg.strict_coexistence:
                with sl.lock:
                    if sl.circuit_state == CircuitState.CLOSED:
                        return True
            elif sl.is_available():
                return True
        return False

    def is_local_gpu_busy(self) -> bool:
        g = self.slots.get("gpu-local")
        if g and (g.active_requests > 0 or g.external_busy):
            return True
        if self.shm_gate_active or self.gpu_util_pct > 25.0:
            return True
        return False

    def _compute_coexistence_math(self) -> Tuple[float, float, float]:
        """Returns (g_net_tps, gpu_slowdown_pct, gpu_conc_itl_p95_ms)."""
        g = self.slots.get("gpu-local")
        c = self.slots.get("cpu-local")
        t_gpu_solo = g.ewma_solo_tps if g else 100.7
        t_gpu_conc = (g.ewma_conc_tps if (g and g.has_conc_sample) else t_gpu_solo)
        t_cpu_conc = (c.ewma_conc_tps if c else 0.0)

        delta_gpu = max(0.0, t_gpu_solo - t_gpu_conc)
        slowdown_pct = (delta_gpu / max(1e-3, t_gpu_solo)) * 100.0
        g_net = t_cpu_conc - delta_gpu
        itl_p95 = percentile(list(g.itl_conc_ms), 95.0) if (g and g.itl_conc_ms) else 0.0
        return g_net, slowdown_pct, itl_p95

    def _evaluate_governor_step(self) -> None:
        if self.cfg.strict_coexistence:
            with self._eval_lock:
                self._evaluate_governor_step_locked()
        else:
            self._evaluate_governor_step_locked()

    def _evaluate_governor_step_locked(self) -> None:
        smc = self.sensors.read_smc_snapshot()
        temp_c = smc.get("TCXc", -1.0) if smc else self.sensors.read_cpu_temp_c()
        if temp_c < 10.0 or temp_c > 130.0:
            temp_c = self.sensors.read_cpu_temp_c()
        gpu_edge_c = smc.get("TG0D", -1.0)
        gpu_junc_c = smc.get("TG1D", -1.0)
        cpu_pwr_w = smc.get("PCTR", -1.0)
        smc_gpu_pwr_w = smc.get("PGTR", -1.0)
        rad_pwr_w = smc.get("PZ0G", -1.0)
        fan_rpm = smc.get("F0Ac", -1.0)
        fan_max_rpm = smc.get("F0Mx", -1.0)

        mem_gib, swap_mib = self.sensors.read_mem_and_swap()
        swap_delta = max(0.0, swap_mib - self.sensors.startup_swap_mib)
        gpu_util, gpu_pwr, shm_act = self.sensors.read_gpu_telemetry()
        if gpu_pwr < 0.0 and smc_gpu_pwr_w >= 0.0:
            gpu_pwr = smc_gpu_pwr_w
        g_net, slowdown_pct, gpu_itl_p95 = self._compute_coexistence_math()

        eff_swap = swap_mib if self.cfg.strict_zero_swap else swap_delta
        now = time.monotonic()

        # Determine target state from physical invariants (4-band shared-radiator hysteresis)
        hard_reasons: List[str] = []
        thermal_breach = False
        hard_host_lockout = False
        eff_thermal_shed_c = self.cfg.thermal_shed_c
        if self.cfg.strict_coexistence and self.cfg.host_thermal_limit_c > 0.0:
            eff_thermal_shed_c = min(eff_thermal_shed_c, self.cfg.host_thermal_limit_c)

        if self.cfg.strict_coexistence:
            if (getattr(self.sensors, "_os", "") == "linux"
                    and not getattr(self.sensors, "_cpu_inputs", [])):
                hard_reasons.append("missing_linux_cpu_sensor")
                thermal_breach = hard_host_lockout = True
            if self.cfg.thermal_lockout_file and os.path.exists(self.cfg.thermal_lockout_file):
                hard_reasons.append("thermal_lockout_file")
                thermal_breach = True
                hard_host_lockout = True
            if not 10.0 <= temp_c <= 130.0:
                hard_reasons.append(f"unknown_or_invalid_cpu_temp_{temp_c:.1f}C")
                thermal_breach = True
                if self.cfg.host_thermal_limit_c > 0.0:
                    hard_host_lockout = True
            elif temp_c >= eff_thermal_shed_c or temp_c >= 92.0:
                hard_reasons.append(f"thermal_{temp_c:.1f}C>={eff_thermal_shed_c:.1f}C")
                thermal_breach = True
                if self.cfg.host_thermal_limit_c > 0.0 and temp_c >= self.cfg.host_thermal_limit_c:
                    hard_host_lockout = True
            if not math.isfinite(swap_mib) or swap_mib != 0:
                hard_reasons.append("swap_active_or_unknown")
            if not math.isfinite(mem_gib) or mem_gib <= 0.0:
                hard_reasons.append(f"unknown_mem_avail_{mem_gib:.2f}GiB")
        else:
            if temp_c > self.cfg.thermal_shed_c or temp_c >= 92.0:
                hard_reasons.append(f"thermal_{temp_c:.1f}C>{self.cfg.thermal_shed_c:.1f}C")
                thermal_breach = True

        if gpu_edge_c >= (94.0 if self.cfg.strict_coexistence else 95.0):
            hard_reasons.append(f"gpu_edge_TG0D_{gpu_edge_c:.1f}C")
            thermal_breach = True
        if gpu_junc_c >= 107.0:
            hard_reasons.append(f"gpu_junc_TG1D_{gpu_junc_c:.1f}C>=107.0C")
            thermal_breach = True
        if eff_swap > self.cfg.swap_shed_mib:
            hard_reasons.append(f"swap_{eff_swap:.1f}MiB>{self.cfg.swap_shed_mib:.1f}MiB")
        if 0.0 < mem_gib < self.cfg.min_mem_avail_gib:
            hard_reasons.append(f"mem_avail_{mem_gib:.2f}GiB<{self.cfg.min_mem_avail_gib:.2f}GiB")

        gpu_slot = self.slots.get("gpu-local")
        has_conc_evidence = bool(gpu_slot and gpu_slot.has_conc_sample)

        with self._lock:
            prev_state = self.state
            self._last_eval_ts = now
            self.cpu_temp_c = temp_c
            self.gpu_edge_c = gpu_edge_c
            self.gpu_junc_c = gpu_junc_c
            self.cpu_power_w = cpu_pwr_w
            self.rad_power_w = rad_pwr_w
            self.fan_rpm = fan_rpm
            self.fan_max_rpm = fan_max_rpm
            self.mem_avail_gib = mem_gib
            self.swap_used_mib = swap_mib
            self.swap_delta_mib = swap_delta
            self.gpu_util_pct = gpu_util
            self.gpu_power_w = gpu_pwr
            self.shm_gate_active = shm_act
            self.g_net_tps = g_net
            self.gpu_slowdown_pct = slowdown_pct

            if hard_reasons:
                self._last_breach_ts = now
                self._ever_breached = True
                self._clean_recovery_streak = 0
                self.thermal_lockout_active = thermal_breach or (self.cfg.strict_coexistence and self.thermal_lockout_active)
                self.host_hard_lockout = hard_host_lockout or (self.cfg.strict_coexistence and self.host_hard_lockout)
                self.state = (
                    GovernorState.SHED_TO_MESH if self.has_healthy_mesh_cpu() else GovernorState.SHED_TO_GPU
                )
                self.state_reason = ",".join(hard_reasons)
                if self.state != prev_state:
                    self._state_epoch += 1
                return

            idle_only_reasons: List[str] = []
            if gpu_edge_c >= 93.0:
                idle_only_reasons.append(f"TG0D_{gpu_edge_c:.1f}C>=93.0C")
            if gpu_junc_c >= 105.0:
                idle_only_reasons.append(f"TG1D_{gpu_junc_c:.1f}C>=105.0C")
            if temp_c >= 89.0:
                idle_only_reasons.append(f"TCXc_{temp_c:.1f}C>=89.0C")
            slowdown_idle_limit = (
                self.cfg.max_gpu_slowdown_pct
                if self.cfg.strict_coexistence
                else min(self.cfg.max_gpu_slowdown_pct + 1.0, 1.7)
            )
            itl_idle_limit = (
                self.cfg.max_gpu_itl_p95_ms
                if self.cfg.strict_coexistence
                else self.cfg.max_gpu_itl_p95_ms + 1.0
            )
            if has_conc_evidence and (
                g_net <= 0.0
                or slowdown_pct > (slowdown_idle_limit + (1e-9 if self.cfg.strict_coexistence else 0.0))
                or (gpu_itl_p95 > itl_idle_limit)
            ):
                idle_only_reasons.append(
                    f"gnet_{g_net:+.2f}tps_slowdown_{slowdown_pct:.2f}%_itl95_{gpu_itl_p95:.1f}ms"
                )
            # A lesser breach must never release a previous thermal lockout.
            if self.cfg.strict_coexistence and self.thermal_lockout_active and idle_only_reasons:
                self._last_breach_ts = now
                self._clean_recovery_streak = 0
                return
            if idle_only_reasons:
                self._last_breach_ts = now
                self._ever_breached = True
                self._clean_recovery_streak = 0
                if self.cfg.strict_coexistence and self.state != GovernorState.GPU_IDLE_ONLY:
                    self._last_reprobe_ts = now
                self.state = GovernorState.GPU_IDLE_ONLY
                self.state_reason = ",".join(idle_only_reasons)
                if self.state != prev_state:
                    self._state_epoch += 1
                return

            soft_reasons: List[str] = []
            cpu_sl = self.slots.get("cpu-local")
            single_slot_strict = bool(self.cfg.strict_coexistence and cpu_sl is not None and cpu_sl.max_conc <= 1)
            if temp_c > self.cfg.thermal_soft_c or temp_c > 85.0:
                soft_reasons.append(f"soft_temp_{temp_c:.1f}C")
            if gpu_edge_c > 91.0:
                soft_reasons.append(f"soft_TG0D_{gpu_edge_c:.1f}C")
            if gpu_junc_c > 102.5:
                soft_reasons.append(f"soft_TG1D_{gpu_junc_c:.1f}C")
            if rad_pwr_w > 135.0:
                soft_reasons.append(f"soft_PZ0G_{rad_pwr_w:.1f}W")
            if fan_rpm >= 2800.0 and gpu_edge_c >= 90.0:
                soft_reasons.append(f"soft_fan_{fan_rpm:.0f}rpm_TG0D_{gpu_edge_c:.1f}C")
            if (not single_slot_strict) and has_conc_evidence and slowdown_pct > self.cfg.max_gpu_slowdown_pct * 0.75:
                soft_reasons.append(f"soft_slowdown_{slowdown_pct:.2f}%")
            if (not single_slot_strict) and gpu_itl_p95 > self.cfg.max_gpu_itl_p95_ms:
                soft_reasons.append(f"soft_itl95_{gpu_itl_p95:.1f}ms")
            if gpu_pwr > self.cfg.gpu_prefill_power_w:
                soft_reasons.append(f"gpu_power_burst_{gpu_pwr:.0f}W")

            if soft_reasons:
                self._last_breach_ts = now
                self._ever_breached = True
                self._clean_recovery_streak = 0
                if self.state not in (GovernorState.SHED_TO_MESH, GovernorState.SHED_TO_GPU):
                    if single_slot_strict:
                        if self.state != GovernorState.GPU_IDLE_ONLY:
                            self._last_reprobe_ts = now
                        self.state = GovernorState.GPU_IDLE_ONLY
                    else:
                        self.state = GovernorState.COEXIST_THROTTLED
                    self.state_reason = ",".join(soft_reasons)
                    if self.state != prev_state:
                        self._state_epoch += 1
                return

            # Recovery hysteresis: require cooldown_s (20s from SHED, 15s otherwise) + clean margins
            # Recovery also needs consecutive polls separated in time.
            in_shed = self.state in (GovernorState.SHED_TO_MESH, GovernorState.SHED_TO_GPU)
            hold_s = max(self.cfg.upshift_cooldown_s, 20.0 if in_shed else 15.0)
            if self.cfg.strict_coexistence:
                temp_ok = (10.0 <= temp_c <= min(self.cfg.thermal_recover_c, 80.0 if in_shed else 81.0))
                mem_ok = (mem_gib >= self.cfg.min_mem_avail_gib + 0.5)
            else:
                temp_ok = (temp_c < 0.0) or (temp_c <= min(self.cfg.thermal_recover_c, 80.0 if in_shed else 81.0))
                mem_ok = (mem_gib < 0.0) or (mem_gib >= self.cfg.min_mem_avail_gib + 0.5)
            edge_ok = (gpu_edge_c < 0.0) or (gpu_edge_c <= (88.0 if in_shed else 88.5))
            junc_ok = (gpu_junc_c < 0.0) or (gpu_junc_c <= (99.0 if in_shed else 99.5))
            rad_ok = (rad_pwr_w < 0.0) or (rad_pwr_w <= 126.0)
            swap_ok = eff_swap <= self.cfg.swap_recover_mib
            all_clean = temp_ok and edge_ok and junc_ok and rad_ok and swap_ok and mem_ok
            if all_clean:
                # Multiple queued admissions can trigger evaluations in one poll interval.
                if now - self._last_clean_sample_ts >= self.cfg.poll_interval_s:
                    self._clean_recovery_streak += 1
                    self._last_clean_sample_ts = now
            else:
                self._clean_recovery_streak = 0

            need_streak = self.cfg.recovery_clean_samples if (self.cfg.strict_coexistence and self._ever_breached) else 1
            if all_clean and (now - self._last_breach_ts) >= hold_s and self._clean_recovery_streak >= need_streak:
                self.thermal_lockout_active = False
                self.host_hard_lockout = False
                self.state = GovernorState.COEXIST_FULL
                self.state_reason = f"healthy_gnet_{g_net:+.1f}tps"
                if self.state != prev_state:
                    self._state_epoch += 1

    def _governor_loop(self) -> None:
        while not self._stop_evt.wait(self.cfg.poll_interval_s):
            try:
                self._evaluate_governor_step()
            except Exception:
                pass

    def _refresh_models_once(self) -> None:
        for sl in self.slots.values():
            self._probe_slot_health(sl, fetch_model=True)

    def _probe_slot_health(self, sl: BackendSlot, fetch_model: bool = False) -> None:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = http.client.HTTPConnection(sl.host, sl.port, timeout=1.2 if sl.is_local else 2.2)
            path = "/v1/models" if fetch_model else "/health"
            conn.request("GET", path)
            resp = conn.getresponse()
            raw = resp.read()
            if 200 <= resp.status < 300:
                if fetch_model:
                    data = json.loads(raw.decode("utf-8", errors="ignore"))
                    items = data.get("data") or []
                    if items and isinstance(items[0], dict) and items[0].get("id"):
                        sl.native_model_id = str(items[0]["id"])
                with sl.lock:
                    if sl.circuit_state != CircuitState.CLOSED:
                        sl.circuit_state = CircuitState.CLOSED
                        sl.consec_failures = 0
                # Check /slots on local GPU server to detect direct external traffic
                if sl.slot_id == "gpu-local" and not fetch_model:
                    conn.request("GET", "/slots")
                    sresp = conn.getresponse()
                    sraw = sresp.read()
                    if sresp.status == 200:
                        slots_json = json.loads(sraw.decode("utf-8", errors="ignore"))
                        if isinstance(slots_json, list):
                            sl.external_busy = any(bool(x.get("is_processing")) for x in slots_json)
            elif not fetch_model and resp.status >= 500:
                sl.record_failure()
        except Exception:
            if not fetch_model or self.cfg.strict_coexistence:
                # Keep passive circuit state accurate if daemon went down (and fail-open prevention at startup)
                with sl.lock:
                    if self.cfg.strict_coexistence and not sl.is_local:
                        sl.circuit_state = CircuitState.OPEN
                        sl.circuit_open_until = time.monotonic() + sl.open_cooldown_s
                        sl.consec_failures += 1
                    elif sl.circuit_state == CircuitState.CLOSED and sl.consec_failures >= 1:
                        sl.circuit_state = CircuitState.OPEN
                        sl.circuit_open_until = time.monotonic() + sl.open_cooldown_s
                    else:
                        sl.consec_failures += 1
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _health_probe_loop(self) -> None:
        tick = 0
        while not self._stop_evt.wait(2.5):
            tick += 1
            for sl in self.slots.values():
                self._probe_slot_health(sl, fetch_model=(tick % 12 == 0))

    # --- Routing & Candidate Chain Construction ---

    def _session_key(self, body: Dict[str, Any], headers: Any) -> Optional[str]:
        sid = headers.get("X-Session-Id") or body.get("user")
        if sid:
            return str(sid)
        msgs = body.get("messages") or []
        if len(msgs) < 3:
            return None
        seed = json.dumps(msgs[:2], sort_keys=True)[:512].encode("utf-8", errors="ignore")
        return hashlib.sha256(seed).hexdigest()[:16]

    def local_cpu_allowed_concurrency(self, *, consume_reprobe: bool = True) -> int:
        cpu_sl = self.slots.get("cpu-local")
        if not cpu_sl:
            return 0
        if self.cfg.strict_coexistence and (self.thermal_lockout_active or self.host_hard_lockout):
            return 0
        st = self.state
        if st in (GovernorState.SHED_TO_MESH, GovernorState.SHED_TO_GPU):
            return 0
        if st == GovernorState.GPU_IDLE_ONLY:
            if not self.is_local_gpu_busy():
                return cpu_sl.max_conc
            # Periodic single-stream re-probe every 60s to see if G_net recovered
            now = time.monotonic()
            if (now - self._last_reprobe_ts) >= self.cfg.reprobe_interval_s:
                if consume_reprobe:
                    self._last_reprobe_ts = now
                return min(1, cpu_sl.max_conc)
            return 0
        if st == GovernorState.COEXIST_THROTTLED:
            return min(1, cpu_sl.max_conc)
        return cpu_sl.max_conc

    @staticmethod
    def _available_slots(slot: BackendSlot) -> int:
        """Bounded read of concurrent traffic outside this router. Never infer idle on error."""
        conn = http.client.HTTPConnection(slot.host, slot.port, timeout=1.0)
        try:
            conn.request("GET", "/slots")
            response = conn.getresponse()
            if response.status != 200:
                return 0
            raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                return 0
            rows = _strict_json(raw.decode("utf-8"))
            if not isinstance(rows, list) or not rows:
                return 0
            seen = set()
            busy = 0
            for row in rows:
                if not isinstance(row, dict) or type(row.get("is_processing")) is not bool:
                    return 0
                idx = row.get("id")
                if type(idx) is not int or idx < 0 or idx in seen:
                    return 0
                seen.add(idx)
                busy += int(row["is_processing"])
            return max(0, min(slot.max_conc, len(rows)) - busy)
        except (ValueError, OSError, http.client.HTTPException, RecursionError):
            return 0
        finally:
            conn.close()

    def try_acquire_slot(self, slot: BackendSlot, *, force_fresh_eval: bool = False,
                         prompt_tokens: int = 0) -> bool:
        """Atomically evaluate fresh telemetry + reserve one slot unit under strict_coexistence."""
        if not self.cfg.strict_coexistence:
            with slot.lock:
                slot.active_requests += 1
                return True
        if self.slots.get(slot.slot_id) is not slot:
            return False
        if slot.is_local and slot.slot_id != f"{slot.bus}-local":
            return False
        with self._eval_lock:
            # An observation cannot reserve other clients. Conservatively charge
            # our own in-flight work too, including requests just being submitted.
            with slot.lock:
                waiting = slot.drain_pending
            capacity = self._available_slots(slot) if self.cfg.check_slot_occupancy or waiting else slot.max_conc
            now = time.monotonic()
            if waiting or force_fresh_eval or self._last_eval_ts < 0.0 or (now - self._last_eval_ts) > self.cfg.telemetry_max_age_s:
                try:
                    self._evaluate_governor_step_locked()
                except (OSError, ValueError, TypeError, OverflowError, RuntimeError):
                    self._last_eval_ts = -1e9
                    self._clean_recovery_streak = 0
                    self._ever_breached = True
                    self._last_breach_ts = now
                    self.host_hard_lockout = self.thermal_lockout_active = True
                    self.state = GovernorState.SHED_TO_GPU
                    self.state_reason = "sensor_read_failed"
                    return False
            with slot.lock:
                if slot.drain_pending:
                    # A client disconnect alone proves nothing about backend work.
                    if not waiting or slot.active_requests or capacity != slot.max_conc:
                        slot.drain_idle_samples = 0
                        return False
                    slot.drain_idle_samples += 1
                    if slot.drain_idle_samples < 2:
                        return False
                    slot.drain_pending = False
                    slot.drain_idle_samples = 0
                if slot.active_requests >= capacity or slot.circuit_state != CircuitState.CLOSED:
                    return False
                if slot.slot_id == "gpu-local" and self.host_hard_lockout:
                    return False
                if slot.slot_id == "cpu-local":
                    if self.thermal_lockout_active or self.host_hard_lockout:
                        return False
                    if not self._local_cpu_can_admit(prompt_tokens, consume_reprobe=False):
                        return False
                    cap = self.local_cpu_allowed_concurrency(consume_reprobe=False)
                else:
                    cap = slot.max_conc
                if cap <= 0 or slot.active_requests >= cap:
                    return False
                if slot.slot_id == "cpu-local":
                    self.local_cpu_allowed_concurrency(consume_reprobe=True)
                slot.active_requests += 1
                return True

    def build_candidate_chain(
        self,
        body: Dict[str, Any],
        headers: Any,
    ) -> Tuple[List[BackendSlot], TaskClass, str]:
        req_model = str(body.get("model") or "kettle/auto").strip()
        hdr_target = (headers.get("X-Kettle-Target") or "").strip().lower()
        task_cls, est_ptoks, cls_reason = classify_chat_request(body)

        # Ordered slot ID helpers
        mesh_cpus = ["cometlake-ddr4-cpu", "imac-cpu"] if self.enable_mesh else []
        mesh_long = ["imac-cpu", "cometlake-ddr4-cpu"] if self.enable_mesh else []
        gpus = ["gpu-local"] + (["cometlake-ddr4-gpu"] if self.enable_mesh else [])

        # 1. Explicit virtual model or header target
        if hdr_target == "gpu" or req_model in ("kettle/fast-gpu", "kettle/dual-verify"):
            order = gpus if self.cfg.strict_coexistence else (gpus + ["cpu-local"] + mesh_cpus)
            reason = f"explicit_gpu({cls_reason})"
        elif hdr_target == "imac" or req_model == "kettle/long-ctx":
            order = mesh_long + gpus + ([] if self.cfg.strict_coexistence else ["cpu-local"])
            reason = f"explicit_long_ctx({cls_reason})"
        elif hdr_target == "mesh" or req_model == "kettle/mesh-cpu":
            order = mesh_cpus + ["cpu-local"] + gpus
            reason = f"explicit_mesh_cpu({cls_reason})"
        elif hdr_target == "cpu" or req_model == "kettle/sidecar-cpu":
            order = self._sidecar_order(est_ptoks, mesh_cpus, mesh_long, gpus, task_cls)
            reason = f"explicit_sidecar({cls_reason},gov={self.state.name})"
        elif task_cls in SIDECAR_TASK_CLASSES:
            order = self._sidecar_order(est_ptoks, mesh_cpus, mesh_long, gpus, task_cls)
            reason = f"auto_sidecar({task_cls.value}:{cls_reason},ptoks={est_ptoks},gov={self.state.name})"
        else:
            order = gpus if self.cfg.strict_coexistence else (gpus + mesh_cpus + ["cpu-local"])
            reason = f"auto_gpu({task_cls.value}:{cls_reason},ptoks={est_ptoks})"

        # Sticky KV/SSM session affinity promotion (only if sticky slot is healthy & within cap)
        skey = self._session_key(body, headers)
        now = time.monotonic()
        if skey and req_model == "kettle/auto" and not hdr_target:
            with self._lock:
                aff = self._affinity.get(skey)
                if aff and aff[1] > now and aff[0] in order[:2]:
                    sticky_id = aff[0]
                    if sticky_id != "cpu-local" or self._local_cpu_can_admit(est_ptoks, consume_reprobe=False):
                        order = [sticky_id] + [x for x in order if x != sticky_id]
                        reason = f"kv_sticky:{sticky_id}+" + reason

        chain: List[BackendSlot] = []
        seen = set()
        for sid in order:
            if sid in seen or sid not in self.slots:
                continue
            seen.add(sid)
            sl = self.slots[sid]
            if self.cfg.strict_coexistence:
                with sl.lock:
                    if sl.circuit_state != CircuitState.CLOSED:
                        continue
            elif not sl.is_available(now):
                continue
            if sid == "cpu-local":
                if not self._local_cpu_can_admit(est_ptoks, consume_reprobe=not self.cfg.strict_coexistence):
                    continue
            elif self.cfg.strict_coexistence:
                if sid == "gpu-local" and self.host_hard_lockout:
                    continue
                with sl.lock:
                    if sl.active_requests >= sl.max_conc:
                        continue
            chain.append(sl)

        # Fail-safe: in legacy mode never drop; in strict_coexistence refuse instead of bypassing thermal/capacity gates!
        if not chain:
            if self.cfg.strict_coexistence:
                reason += "+refused_strict_gate"
            else:
                for sid in gpus + mesh_cpus + ["cpu-local"]:
                    if sid in self.slots and sid not in seen:
                        chain.append(self.slots[sid])
                if not chain:
                    chain = list(self.slots.values())
                reason += "+failsafe_all_open"

        return chain, task_cls, reason

    def _local_cpu_can_admit(self, est_ptoks: int, *, consume_reprobe: bool = True) -> bool:
        cpu_sl = self.slots.get("cpu-local")
        if not cpu_sl:
            return False
        cap = self.local_cpu_allowed_concurrency(consume_reprobe=consume_reprobe)
        if cap <= 0 or cpu_sl.active_requests >= cap:
            return False
        p_cap = (
            self.cfg.sidecar_prompt_cap_throttled
            if (self.state == GovernorState.COEXIST_THROTTLED or self.is_local_gpu_busy())
            else self.cfg.sidecar_prompt_cap_full
        )
        return est_ptoks <= p_cap

    def _sidecar_order(
        self,
        est_ptoks: int,
        mesh_cpus: List[str],
        mesh_long: List[str],
        gpus: List[str],
        task_cls: TaskClass,
    ) -> List[str]:
        if task_cls == TaskClass.COMPACTION and est_ptoks > 1500 and mesh_long:
            return mesh_long + gpus + ["cpu-local"]
        can_cpu = self._local_cpu_can_admit(est_ptoks, consume_reprobe=not self.cfg.strict_coexistence)
        if can_cpu:
            return ["cpu-local"] + mesh_cpus + gpus
        # Local CPU is at concurrency limit, prompt-capped, or governor-shed -> overflow!
        return mesh_cpus + gpus + ([] if self.cfg.strict_coexistence else ["cpu-local"])

    def remember_affinity(self, body: Dict[str, Any], headers: Any, slot_id: str) -> None:
        skey = self._session_key(body, headers)
        if not skey:
            return
        with self._lock:
            self._affinity[skey] = (slot_id, time.monotonic() + 600.0)
            self._affinity.move_to_end(skey)
            while len(self._affinity) > 512:
                self._affinity.popitem(last=False)

    def spawn_dual_verify(self, body: Dict[str, Any], primary_text: str, session_id: str) -> None:
        """Async non-blocking sidecar review for virtual model kettle/dual-verify."""
        candidates = [
            self.slots[s]
            for s in (["cometlake-ddr4-cpu", "cpu-local", "imac-cpu"] if self.enable_mesh else ["cpu-local"])
            if s in self.slots and self.slots[s].is_available()
        ]
        if not candidates or not isinstance(primary_text, str) or not primary_text.strip():
            return
        target = candidates[0]
        if target.slot_id == "cpu-local" and not self._local_cpu_can_admit(512, consume_reprobe=False):
            return

        def _worker() -> None:
            review_payload = {
                "model": target.native_model_id,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Audit the generated code/response for syntax bugs, missing imports, "
                            "or edge-case regressions in <=80 words."
                        ),
                    },
                    {"role": "user", "content": primary_text[-3500:]},
                ],
                "max_tokens": 128,
                "temperature": 0.0,
                "stream": False,
            }
            conn: Optional[http.client.HTTPConnection] = None
            if not self.try_acquire_slot(target, force_fresh_eval=True,
                                         prompt_tokens=classify_chat_request(review_payload)[1]):
                return
            active_guard = None
            try:
                conn = target.pool.acquire(read_timeout_s=30.0)
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(review_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                if self.cfg.strict_coexistence and target.slot_id == "cpu-local":
                    active_guard = ActiveCPUGuard(self, target, conn.sock)
                resp = conn.getresponse()
                raw = resp.read(MAX_GUARDED_BYTES + 1)
                if active_guard and active_guard.stop():
                    return
                if resp.status == 200:
                    if self.cfg.enable_sidecar_output_guard and _validate_sidecar(
                            raw, review_payload, False,
                            _SidecarContract(review_payload) if self.cfg.strict_sidecar_contract else None):
                        target.record_failure()
                        return
                    j = json.loads(raw.decode("utf-8", errors="ignore"))
                    note = ((j.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                    with self._lock:
                        self.dual_verify_cache[session_id] = note.strip()
                        while len(self.dual_verify_cache) > 128:
                            self.dual_verify_cache.popitem(last=False)
                    target.pool.release(conn)
                    conn = None
            except Exception:
                pass
            finally:
                if active_guard:
                    active_guard.stop()
                with target.lock:
                    target.active_requests -= 1
                if conn is not None:
                    conn.close()

        threading.Thread(target=_worker, name="kettle-dual-verify", daemon=True).start()


# ---------------------------------------------------------------------------
# Threaded HTTP/1.1 SSE & JSON Handler
# ---------------------------------------------------------------------------

class ThreadingKettleHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], router: KettleRouterCore) -> None:
        super().__init__(server_address, KettleRequestHandler)
        self.router = router


class ActiveCPUGuard:
    """Interrupt only the owned upstream socket. Re-admit after observed idle."""
    def __init__(self, router, slot, sock):
        self.router, self.slot, self.sock = router, slot, sock
        self.stopped = threading.Event()
        self.tripped = threading.Event()
        self.worker = threading.Thread(target=self._watch, daemon=True)
        self.worker.start()

    def stop(self):
        self.stopped.set()
        self.worker.join()
        return self.tripped.is_set()

    def _watch(self):
        cfg = self.router.cfg
        limit = min(cfg.host_thermal_limit_c, cfg.thermal_shed_c)
        while not self.stopped.wait(0.1):
            try:
                reading = self.router.sensors.read_cpu_temp_c()
                ok = math.isfinite(reading) and 10.0 <= reading < limit
            except Exception:
                ok = False
            if self.stopped.is_set():
                return
            if ok:
                continue
            self.tripped.set()
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            # Admission and the governor share lock order. Keep the slot charged
            # until this thread joins, even if shutdown immediately interrupts read.
            with self.router._eval_lock:
                with self.slot.lock:
                    self.slot.drain_pending = True
                    self.slot.drain_idle_samples = 0
                with self.router._lock:
                    self.router.thermal_lockout_active = True
                    self.router.host_hard_lockout = True
                    self.router.state = GovernorState.SHED_TO_GPU
                    self.router.state_reason = "active_cpu_thermal_abort"
                    self.router._last_eval_ts = -1e9
                    self.router._last_breach_ts = time.monotonic()
                    self.router._ever_breached = True
                    self.router._clean_recovery_streak = 0
                    self.router._state_epoch += 1
            return


class KettleRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Quiet per-chunk noise; errors & startup logged explicitly
        return

    def _set_nodelay(self) -> None:
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

    def _send_json(self, status: int, payload: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, X-Kettle-Target, X-Session-Id",
        )
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        self._set_nodelay()
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        router: KettleRouterCore = self.server.router  # type: ignore[attr-defined]

        if path in ("/v1/models", "/models"):
            now_unix = int(time.time())
            items: List[Dict[str, Any]] = []
            for vm in VIRTUAL_MODELS:
                items.append({
                    "id": vm,
                    "object": "model",
                    "created": now_unix,
                    "owned_by": "usualkettle-router",
                })
            for sl in router.slots.values():
                items.append({
                    "id": f"{sl.slot_id}/{sl.native_model_id}",
                    "object": "model",
                    "created": now_unix,
                    "owned_by": f"usualkettle-{sl.host_label}",
                    "kettle_slot": {
                        "slot_id": sl.slot_id,
                        "bus": sl.bus,
                        "host": sl.host_label,
                        "native_model": sl.native_model_id,
                        "circuit": sl.circuit_state.name,
                        "active_requests": sl.active_requests,
                        "ewma_solo_tps": round(sl.ewma_solo_tps, 2),
                        "ewma_conc_tps": round(sl.ewma_conc_tps, 2),
                    },
                })
            self._send_json(200, {"object": "list", "data": items})
            return

        if path in ("/v1/health", "/health"):
            slots_status = {}
            for sid, sl in router.slots.items():
                slots_status[sid] = {
                    "url": sl.base_url,
                    "bus": sl.bus,
                    "host": sl.host_label,
                    "native_model": sl.native_model_id,
                    "circuit": sl.circuit_state.name,
                    "active_requests": sl.active_requests,
                    "requests_ok": sl.requests_ok,
                    "requests_err": sl.requests_err,
                    "ttft_p50_ms": round(percentile(list(sl.ttft_ms), 50.0), 2),
                    "itl_solo_p50_ms": round(percentile(list(sl.itl_solo_ms), 50.0), 2),
                    "itl_solo_p95_ms": round(percentile(list(sl.itl_solo_ms), 95.0), 2),
                    "itl_conc_p50_ms": round(percentile(list(sl.itl_conc_ms), 50.0), 2),
                    "itl_conc_p95_ms": round(percentile(list(sl.itl_conc_ms), 95.0), 2),
                    "ewma_solo_tps": round(sl.ewma_solo_tps, 2),
                    "ewma_conc_tps": round(sl.ewma_conc_tps, 2),
                }
            any_up = any(sl.circuit_state != CircuitState.OPEN for sl in router.slots.values())
            self._send_json(
                200 if any_up else 503,
                {
                    "status": "ok" if any_up else "degraded",
                    "governor": {
                        "state": router.state.name,
                        "reason": router.state_reason,
                        "local_cpu_allowed_conc": router.local_cpu_allowed_concurrency(consume_reprobe=not router.cfg.strict_coexistence),
                        "g_net_tps": round(router.g_net_tps, 2),
                        "gpu_slowdown_pct": round(router.gpu_slowdown_pct, 2),
                    },
                    "hardware": {
                        "cpu_temp_c": round(router.cpu_temp_c, 1),
                        "mem_avail_gib": round(router.mem_avail_gib, 2),
                        "swap_used_mib": round(router.swap_used_mib, 1),
                        "swap_delta_mib": round(router.swap_delta_mib, 1),
                        "gpu_util_pct": round(router.gpu_util_pct, 1),
                        "gpu_power_w": round(router.gpu_power_w, 1),
                        "shm_cuda_gate_active": router.shm_gate_active,
                    },
                    "tailnet_mesh_enabled": router.enable_mesh,
                    "slots": slots_status,
                },
            )
            return

        if path == "/metrics":
            text = self._render_prometheus_metrics(router).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)
            self.wfile.flush()
            return

        self._send_json(404, {"error": {"message": f"Unknown endpoint {path}", "type": "not_found"}})

    def end_headers(self) -> None:
        self._reply_started = True
        super().end_headers()

    def do_POST(self) -> None:
        self._reply_started = False
        self._set_nodelay()
        path = self.path.split("?", 1)[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": {"message": f"Unsupported POST {path}", "type": "not_found"}})
            return

        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length < 0 or "Transfer-Encoding" in self.headers:
                raise ValueError("expected a content length")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            body = _strict_json(raw_body.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("expected an object")
            if type(body.get("n", 1)) is not int or body.get("n", 1) < 1:
                raise ValueError("expected a positive choice count")
        except (ValueError, RecursionError) as exc:
            self.close_connection = True
            self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
            return

        router: KettleRouterCore = self.server.router  # type: ignore[attr-defined]
        req_model = str(body.get("model") or "kettle/auto")
        is_stream = bool(body.get("stream", False))
        chain, task_cls, route_reason = router.build_candidate_chain(body, self.headers)

        contract = None
        if router.cfg.strict_sidecar_contract and any(slot.bus == "cpu" for slot in chain):
            try:
                contract = _SidecarContract(body)
            except ValueError as exc:
                self._send_json(400, {"error": {"type": "unsupported_sidecar_contract",
                                               "message": str(exc)}})
                return

        attempted_slots: List[str] = []
        last_err = "no_slots_configured"

        if not chain and router.cfg.strict_coexistence:
            self._send_json(
                503,
                {
                    "error": {
                        "message": f"Admission refused under strict coexistence ({route_reason}; gov={router.state.name}:{router.state_reason})",
                        "type": "admission_refused",
                    }
                },
            )
            return

        prompt_tokens = classify_chat_request(body)[1] if router.cfg.strict_coexistence else 0
        for slot in chain:
            upstream_body = dict(body, model=slot.native_model_id)
            encoded = json.dumps(upstream_body).encode("utf-8")
            if not router.try_acquire_slot(slot, force_fresh_eval=True, prompt_tokens=prompt_tokens):
                last_err = "slot_capacity_exhausted"
                continue
            attempted_slots.append(slot.slot_id)
            committed = False
            conn: Optional[http.client.HTTPConnection] = None
            t_req = time.perf_counter()
            active_guard = None
            try:
                # Try up to 2 attempts on same slot in case an idle keep-alive socket closed cleanly
                resp: Optional[http.client.HTTPResponse] = None
                for sock_try in range(2):
                    try:
                        conn = slot.pool.acquire(read_timeout_s=180.0)
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=encoded,
                            headers={"Content-Type": "application/json", "Accept": "text/event-stream" if is_stream else "application/json"},
                        )
                        if router.cfg.strict_coexistence and slot.slot_id == "cpu-local":
                            active_guard = ActiveCPUGuard(router, slot, conn.sock)
                        resp = conn.getresponse()
                        break
                    except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                        if conn is not None:
                            try:
                                conn.close()
                            except Exception:
                                pass
                            conn = None
                        if active_guard:
                            if active_guard.stop():
                                raise
                            active_guard = None
                        if sock_try == 1:
                            raise

                assert resp is not None
                if resp.status >= 500:
                    raise RuntimeError(f"upstream HTTP {resp.status}")

                fallback_from = ",".join(attempted_slots[:-1])
                if len(attempted_slots) > 1:
                    router.fallback_counts[(attempted_slots[-2], slot.slot_id, last_err[:32])] += 1

                meta_headers = {
                    "X-Kettle-Slot": slot.slot_id,
                    "X-Kettle-Bus": slot.bus,
                    "X-Kettle-Host": slot.host_label,
                    "X-Kettle-Task-Class": task_cls.value,
                    "X-Kettle-Route-Reason": route_reason,
                    "X-Kettle-Governor-State": router.state.name,
                    "X-Kettle-GNet-Tps": f"{router.g_net_tps:+.2f}",
                }
                if fallback_from:
                    meta_headers["X-Kettle-Fallback-From"] = fallback_from

                if resp.status >= 400 or (router.cfg.enable_sidecar_output_guard and slot.bus == "cpu"):
                    expected_length = getattr(resp, "length", None)
                    raw = resp.read(MAX_GUARDED_BYTES + 1)
                    if active_guard and active_guard.stop():
                        raise RuntimeError("local CPU thermal abort")
                    # Never return an unread or over-limit socket to the pool.
                    conn.close()
                    conn = None
                    rejected = ""
                    if len(raw) > MAX_GUARDED_BYTES:
                        rejected = "response_too_large"
                    elif expected_length is not None and len(raw) != expected_length:
                        rejected = "truncated_response"
                    elif resp.status < 400:
                        rejected = _validate_sidecar(raw, body, is_stream, contract)
                    committed = True
                    if rejected:
                        slot.record_failure()
                        router.req_counts[(slot.slot_id, task_cls.value, "malformed_guard")] += 1
                        meta_headers["X-Kettle-Quality-Guard"] = rejected
                        self._send_json(502, {"error": {"type": "malformed_sidecar_output",
                            "message": rejected}}, extra_headers=meta_headers)
                        return
                    if resp.status < 400:
                        # Buffered timing must not seed throughput or TTFT estimates.
                        slot.record_success(None, [], None, False, 0)
                        router.remember_affinity(body, self.headers, slot.slot_id)
                        router.req_counts[(slot.slot_id, task_cls.value, "ok_guarded")] += 1
                        meta_headers["X-Kettle-Quality-Guard"] = "contract" if contract is not None else "syntax-only"
                    self.send_response(resp.status)
                    media = "text/event-stream" if is_stream and resp.status < 400 else "application/json"
                    self.send_header("Content-Type", media + "; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    for key, value in meta_headers.items():
                        self.send_header(key, value)
                    self.end_headers()
                    self.wfile.write(raw)
                    self.wfile.flush()
                    return
                if is_stream:
                    committed = True
                    self._relay_sse_stream(
                        router=router,
                        slot=slot,
                        conn=conn,
                        resp=resp,
                        body=body,
                        req_model=req_model,
                        task_cls=task_cls,
                        t_req=t_req,
                        meta_headers=meta_headers,
                    )
                    conn = None  # _relay_sse_stream releases or closes conn
                else:
                    self._relay_json_completion(
                        router=router,
                        slot=slot,
                        conn=conn,
                        resp=resp,
                        body=body,
                        req_model=req_model,
                        task_cls=task_cls,
                        t_req=t_req,
                        meta_headers=meta_headers,
                    )
                    conn = None
                return

            except Exception as exc:
                if active_guard and active_guard.stop():
                    if conn is not None:
                        conn.close()
                    slot.record_failure()
                    router.req_counts[(slot.slot_id, task_cls.value, "thermal_abort")] += 1
                    self._send_json(503, {"error": {"type": "thermal_abort",
                        "message": "Upstream disconnected. Backend drain pending."}})
                    return
                last_err = type(exc).__name__
                slot.record_failure()
                router.req_counts[(slot.slot_id, task_cls.value, "failover_err")] += 1
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                if committed or self._reply_started:
                    # A second HTTP response cannot repair a partially relayed stream.
                    self.close_connection = True
                    return
                continue
            finally:
                if active_guard:
                    active_guard.stop()
                with slot.lock:
                    slot.active_requests = max(0, slot.active_requests - 1)

        if router.cfg.strict_coexistence and last_err == "slot_capacity_exhausted":
            self._send_json(
                503,
                {
                    "error": {
                        "message": f"Atomic slot acquisition refused ({route_reason}): {last_err}",
                        "type": "admission_refused",
                    }
                },
            )
            return

        self._send_json(
            502,
            {
                "error": {
                    "message": f"All candidate slots failed ({','.join(attempted_slots)}): {last_err}",
                    "type": "upstream_unavailable",
                }
            },
        )

    def _is_dual_bus_concurrent(self, router: KettleRouterCore, slot: BackendSlot) -> bool:
        if not slot.is_local:
            return False
        g = router.slots.get("gpu-local")
        c = router.slots.get("cpu-local")
        if not g or not c:
            return False
        if slot.bus == "gpu":
            return c.active_requests > 0
        return (g.active_requests > 0) or g.external_busy or router.shm_gate_active

    def _relay_sse_stream(
        self,
        router: KettleRouterCore,
        slot: BackendSlot,
        conn: Optional[http.client.HTTPConnection],
        resp: http.client.HTTPResponse,
        body: Dict[str, Any],
        req_model: str,
        task_cls: TaskClass,
        t_req: float,
        meta_headers: Dict[str, str],
    ) -> None:
        self.send_response(resp.status)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Access-Control-Allow-Origin", "*")
        # Connection: close gives clean, framing-bug-free EOF across undici/OpenCode, curl -N, and urllib
        self.send_header("Connection", "close")
        for k, v in meta_headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True

        ttft_ms: Optional[float] = None
        itls_ms: List[float] = []
        t_first_tok: Optional[float] = None
        t_last_tok: Optional[float] = None
        t_prev_tok: Optional[float] = None
        gen_tokens = 0
        saw_concurrent = self._is_dual_bus_concurrent(router, slot)
        reported_tps: Optional[float] = None
        collected_text: List[str] = []
        collect_for_verify = (req_model == "kettle/dual-verify")

        client_aborted = False
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                now = time.perf_counter()
                if self._is_dual_bus_concurrent(router, slot):
                    saw_concurrent = True

                # Unguarded streams retain immediate relay.
                try:
                    self.wfile.write(line)
                    if line == b"\n" or line == b"\r\n":
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    client_aborted = True
                    break

                # Passive SSE telemetry extraction
                if line.startswith(b"data:"):
                    dstr = line[5:].strip()
                    if dstr == b"[DONE]":
                        continue
                    try:
                        evt = json.loads(dstr.decode("utf-8", errors="ignore"))
                    except json.JSONDecodeError:
                        continue
                    timings = evt.get("timings")
                    if isinstance(timings, dict) and timings.get("predicted_per_second"):
                        reported_tps = float(timings["predicted_per_second"])
                    choices = evt.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        tok_txt = delta.get("content") or delta.get("reasoning_content") or ""
                        has_tool = bool(delta.get("tool_calls"))
                        if tok_txt or has_tool:
                            gen_tokens += 1
                            if collect_for_verify and tok_txt:
                                collected_text.append(tok_txt)
                            if t_first_tok is None:
                                t_first_tok = now
                                ttft_ms = (now - t_req) * 1000.0
                            elif t_prev_tok is not None:
                                itls_ms.append((now - t_prev_tok) * 1000.0)
                            t_prev_tok = now
                            t_last_tok = now
            if not client_aborted:
                self.wfile.flush()
        finally:
            if conn is not None:
                if not client_aborted and not resp.will_close:
                    # Drain any trailing bytes so keep-alive socket stays clean
                    try:
                        _ = resp.read()
                        slot.pool.release(conn)
                    except Exception:
                        try:
                            conn.close()
                        except Exception:
                            pass
                else:
                    try:
                        conn.close()
                    except Exception:
                        pass

        decode_tps = reported_tps
        if decode_tps is None and t_first_tok is not None and t_last_tok is not None and gen_tokens > 1:
            span = t_last_tok - t_first_tok
            if span > 1e-4:
                decode_tps = (gen_tokens - 1) / span

        if client_aborted:
            return
        slot.record_success(ttft_ms, itls_ms, decode_tps, saw_concurrent, gen_tokens)
        router.remember_affinity(body, self.headers, slot.slot_id)
        router.req_counts[(slot.slot_id, task_cls.value, "ok_sse")] += 1

        if collect_for_verify and collected_text:
            sid = self.headers.get("X-Session-Id") or "default"
            router.spawn_dual_verify(body, "".join(collected_text), sid)

    def _relay_json_completion(
        self,
        router: KettleRouterCore,
        slot: BackendSlot,
        conn: Optional[http.client.HTTPConnection],
        resp: http.client.HTTPResponse,
        body: Dict[str, Any],
        req_model: str,
        task_cls: TaskClass,
        t_req: float,
        meta_headers: Dict[str, str],
    ) -> None:
        saw_concurrent = self._is_dual_bus_concurrent(router, slot)
        raw = resp.read()
        dt = time.perf_counter() - t_req
        if self._is_dual_bus_concurrent(router, slot):
            saw_concurrent = True

        if conn is not None:
            if not resp.will_close:
                slot.pool.release(conn)
            else:
                try:
                    conn.close()
                except Exception:
                    pass

        gen_tokens = 0
        decode_tps: Optional[float] = None
        content_txt = ""
        try:
            parsed = json.loads(raw.decode("utf-8", errors="ignore"))
            timings = parsed.get("timings") or {}
            usage = parsed.get("usage") or {}
            gen_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
            if timings.get("predicted_per_second"):
                decode_tps = float(timings["predicted_per_second"])
            elif dt > 0 and gen_tokens > 0:
                decode_tps = gen_tokens / dt
            choices = parsed.get("choices") or []
            if choices:
                content_txt = ((choices[0].get("message") or {}).get("content")) or ""
        except Exception:
            pass

        slot.record_success(None, [], decode_tps, saw_concurrent, gen_tokens)
        router.remember_affinity(body, self.headers, slot.slot_id)
        router.req_counts[(slot.slot_id, task_cls.value, "ok_json")] += 1

        if req_model == "kettle/dual-verify" and content_txt:
            sid = self.headers.get("X-Session-Id") or "default"
            router.spawn_dual_verify(body, content_txt, sid)

        self.send_response(resp.status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in meta_headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    @staticmethod
    def _render_prometheus_metrics(router: KettleRouterCore) -> str:
        lines = [
            "# HELP kettle_governor_state_code 0=FULL,1=THROTTLED,2=GPU_IDLE_ONLY,3=SHED_MESH,4=SHED_GPU",
            "# TYPE kettle_governor_state_code gauge",
            f"kettle_governor_state_code {int(router.state)}",
            "# HELP kettle_governor_gnet_tps Net dual-bus throughput gain over solo GPU (tok/s)",
            "# TYPE kettle_governor_gnet_tps gauge",
            f"kettle_governor_gnet_tps {router.g_net_tps:.3f}",
            "# HELP kettle_governor_gpu_slowdown_pct Observed concurrent GPU slowdown (%)",
            "# TYPE kettle_governor_gpu_slowdown_pct gauge",
            f"kettle_governor_gpu_slowdown_pct {router.gpu_slowdown_pct:.3f}",
            "# HELP kettle_hw_cpu_temp_celsius Live CPU package temperature (C)",
            "# TYPE kettle_hw_cpu_temp_celsius gauge",
            f"kettle_hw_cpu_temp_celsius {router.cpu_temp_c:.2f}",
            "# HELP kettle_hw_mem_available_gib Live MemAvailable (GiB)",
            "# TYPE kettle_hw_mem_available_gib gauge",
            f"kettle_hw_mem_available_gib {router.mem_avail_gib:.3f}",
            "# HELP kettle_hw_swap_used_mib Live total swap used (MiB)",
            "# TYPE kettle_hw_swap_used_mib gauge",
            f"kettle_hw_swap_used_mib {router.swap_used_mib:.2f}",
            "# HELP kettle_hw_swap_delta_mib Swap growth since router start (MiB)",
            "# TYPE kettle_hw_swap_delta_mib gauge",
            f"kettle_hw_swap_delta_mib {router.swap_delta_mib:.2f}",
            "# HELP kettle_hw_gpu_utilization_pct Live GPU core utilization (%)",
            "# TYPE kettle_hw_gpu_utilization_pct gauge",
            f"kettle_hw_gpu_utilization_pct {router.gpu_util_pct:.1f}",
            "# HELP kettle_hw_gpu_power_watts Live GPU board power (W)",
            "# TYPE kettle_hw_gpu_power_watts gauge",
            f"kettle_hw_gpu_power_watts {router.gpu_power_w:.2f}",
        ]
        for sid, sl in router.slots.items():
            lbl = f'slot="{sid}",host="{sl.host_label}",bus="{sl.bus}"'
            up = 1 if sl.circuit_state != CircuitState.OPEN else 0
            lines.append(f"kettle_router_slot_up{{{lbl}}} {up}")
            lines.append(f"kettle_router_slot_circuit_state{{{lbl}}} {int(sl.circuit_state)}")
            lines.append(f"kettle_router_slot_active_requests{{{lbl}}} {sl.active_requests}")
            lines.append(f"kettle_router_slot_tokens_total{{{lbl}}} {sl.tokens_generated}")
            lines.append(f'kettle_router_tps_ewma{{{lbl},regime="solo"}} {sl.ewma_solo_tps:.3f}')
            lines.append(f'kettle_router_tps_ewma{{{lbl},regime="conc"}} {sl.ewma_conc_tps:.3f}')
            lines.append(f'kettle_router_ttft_ms{{{lbl},quantile="0.5"}} {percentile(list(sl.ttft_ms), 50.0):.2f}')
            lines.append(f'kettle_router_ttft_ms{{{lbl},quantile="0.95"}} {percentile(list(sl.ttft_ms), 95.0):.2f}')
            lines.append(f'kettle_router_itl_ms{{{lbl},regime="solo",quantile="0.95"}} {percentile(list(sl.itl_solo_ms), 95.0):.2f}')
            lines.append(f'kettle_router_itl_ms{{{lbl},regime="conc",quantile="0.95"}} {percentile(list(sl.itl_conc_ms), 95.0):.2f}')
        for (sid, tcls, outc), cnt in sorted(router.req_counts.items()):
            lines.append(f'kettle_router_requests_total{{slot="{sid}",task_class="{tcls}",outcome="{outc}"}} {cnt}')
        for (f_sid, t_sid, rsn), cnt in sorted(router.fallback_counts.items()):
            lines.append(f'kettle_router_fallbacks_total{{from_slot="{f_sid}",to_slot="{t_sid}",reason="{rsn}"}} {cnt}')
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# OpenCode Configuration Emitter (--emit-opencode)
# ---------------------------------------------------------------------------

def generate_opencode_config(
    router_url: str = "http://127.0.0.1:18080/v1",
    enable_mesh: bool = False,
    agents_key: str = "agents",
) -> Dict[str, Any]:
    compaction_model = "kettle/long-ctx" if enable_mesh else "kettle/sidecar-cpu"
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": "kettle/fast-gpu",
        "small_model": "kettle/sidecar-cpu",
        "compaction": {
            "auto": True,
            "prune": True,
        },
        "provider": {
            "kettle": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "UsualKettle Dual-Bus + Tailnet Mesh",
                "options": {
                    "baseURL": router_url,
                    "apiKey": "kettle-local",
                },
                "models": {
                    "auto": {
                        "name": "Kettle Auto (Smart Task + G_net Governor)",
                        "limit": {"context": 32768, "output": 8192},
                    },
                    "fast-gpu": {
                        "name": "Glimmer 1.5 30B (:18081 RTX 3090 Ti Primary)",
                        "limit": {"context": 32768, "output": 8192},
                    },
                    "sidecar-cpu": {
                        "name": "UsualKettle 3B-MoE Sidecar (:18082 DDR4 Coexistent)",
                        "limit": {"context": 16384, "output": 2048},
                    },
                    "mesh-cpu": {
                        "name": "Tailnet Mesh CPU Overflow (cometlake-ddr4 / 2020 iMac)",
                        "limit": {"context": 32768, "output": 4096},
                    },
                    "long-ctx": {
                        "name": "Tailnet High-RAM Compaction (2020 iMac 96 GiB / cometlake-ddr4)",
                        "limit": {"context": 65536, "output": 4096},
                    },
                    "dual-verify": {
                        "name": "Pipelined GPU Stream + Async CPU Sidecar Audit",
                        "limit": {"context": 32768, "output": 8192},
                    },
                },
            }
        },
        agents_key: {
            "build": {
                "model": "kettle/fast-gpu",
                "description": "Primary implementation & multi-file diff agent on RTX 3090 Ti (:18081).",
            },
            "plan": {
                "model": "kettle/fast-gpu",
                "description": "Architecture & root-cause planning on primary GPU (:18081).",
            },
            "explore": {
                "mode": "subagent",
                "model": "kettle/sidecar-cpu",
                "description": "Fast read-only repository search & reconnaissance on CPU sidecar (:18082).",
            },
            "compaction": {
                "model": compaction_model,
            },
            "title": {
                "model": "kettle/sidecar-cpu",
            },
            "summary": {
                "model": "kettle/sidecar-cpu",
            },
            "distill": {
                "mode": "subagent",
                "model": "kettle/sidecar-cpu",
                "description": "Distill verbose pytest/cmake/tsc/ctest stdout into <250-token structured JSON.",
                "system": (
                    "Compress noisy build/test/CLI logs into concise structured JSON with keys: "
                    "{status, failing_targets, root_errors, file_line_refs, next_check}. Never edit files."
                ),
            },
        },
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_slots_from_args(args: argparse.Namespace, toml_cfg: Dict[str, str]) -> Dict[str, BackendSlot]:
    cpu_tps_seed = float(toml_cfg.get("trueline.est_moe_3b_q3_tps", "27.5") or 27.5)
    local_host_label = getattr(args, "host_profile", "auto")
    if local_host_label == "auto":
        local_host_label = toml_cfg.get("meta.hostname", "raptorlake-ddr4") or "raptorlake-ddr4"
    strict_mode = bool(getattr(args, "strict_coexistence", False))
    slots: Dict[str, BackendSlot] = {
        "gpu-local": BackendSlot(
            slot_id="gpu-local",
            base_url=args.gpu_url,
            bus="gpu",
            host_label=local_host_label,
            is_local=True,
            max_conc=args.gpu_max_conc,
            solo_tps_seed=args.gpu_tps_seed,
            max_prompt_tokens=32768,
            pp_tps_est=2500.0,
        ),
        "cpu-local": BackendSlot(
            slot_id="cpu-local",
            base_url=args.cpu_url,
            bus="cpu",
            host_label=local_host_label,
            is_local=True,
            max_conc=args.cpu_max_conc,
            solo_tps_seed=cpu_tps_seed,
            max_prompt_tokens=args.sidecar_max_prompt,
            pp_tps_est=140.0,
        ),
    }
    if args.enable_tailnet_mesh:
        stale_defaults = {"http://peer-cpu:18082", "http://peer-gpu:18081", "http://peer-imac:18082", ""}
        cml_cpu_url = args.cometlake_ddr4_cpu_url
        cml_gpu_url = args.cometlake_ddr4_gpu_url
        imac_cpu_url = args.imac_cpu_url
        if not strict_mode or cml_cpu_url not in stale_defaults:
            slots["cometlake-ddr4-cpu"] = BackendSlot(
                slot_id="cometlake-ddr4-cpu",
                base_url=cml_cpu_url,
                bus="cpu",
                host_label="cometlake-ddr4",
                is_local=False,
                max_conc=1 if strict_mode else 4,
                solo_tps_seed=30.06,  # configs/presets/i9-10900-ddr4.toml
                max_prompt_tokens=8192,
                pp_tps_est=165.0,
            )
        if not strict_mode or cml_gpu_url not in stale_defaults:
            slots["cometlake-ddr4-gpu"] = BackendSlot(
                slot_id="cometlake-ddr4-gpu",
                base_url=cml_gpu_url,
                bus="gpu",
                host_label="cometlake-ddr4",
                is_local=False,
                max_conc=2 if strict_mode else 4,
                solo_tps_seed=88.0,
                max_prompt_tokens=32768,
                pp_tps_est=2200.0,
            )
        if not strict_mode or imac_cpu_url not in stale_defaults:
            slots["imac-cpu"] = BackendSlot(
                slot_id="imac-cpu",
                base_url=imac_cpu_url,
                bus="cpu",
                host_label="imac-2020",
                is_local=False,
                max_conc=1 if strict_mode else 2,
                solo_tps_seed=17.01,  # configs/presets/imac-i9-10910-ddr4-2667.toml
                max_prompt_tokens=32768,
                pp_tps_est=95.0,
            )
    return slots


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="UsualKettle Dual-Slot SSE Router & Tailnet Mesh (:18080/v1)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 or Tailnet IP for mesh)")
    ap.add_argument("--port", type=int, default=18080, help="Router bind port (default: 18080)")
    ap.add_argument("--kettle-config", default="", help="Optional path to kettle.toml preset")
    ap.add_argument("--host-profile", choices=("auto", "raptorlake-ddr4", "cometlake-ddr4"), default="auto")
    ap.add_argument("--gpu-url", default="http://127.0.0.1:18081", help="Local primary GPU endpoint")
    ap.add_argument("--cpu-url", default="http://127.0.0.1:18082", help="Local kettle-serve CPU sidecar endpoint")
    ap.add_argument("--gpu-max-conc", type=int, default=None)
    ap.add_argument("--cpu-max-conc", type=int, default=None)
    ap.add_argument("--gpu-tps-seed", type=float, default=100.7)
    ap.add_argument("--sidecar-max-prompt", type=int, default=1200)

    # Tailnet 3-host mesh flags
    ap.add_argument("--enable-tailnet-mesh", action="store_true", help="Enable cometlake-ddr4 + 2020 iMac Tailnet peers")
    ap.add_argument("--cometlake-ddr4-cpu-url", default="http://peer-cpu:18082")
    ap.add_argument("--cometlake-ddr4-gpu-url", default="http://peer-gpu:18081")
    ap.add_argument("--imac-cpu-url", default="http://peer-imac:18082")

    # Coexistence governor thresholds
    ap.add_argument("--thermal-shed-c", type=float, default=76.0, help="Shed local CPU sidecar above temp (C)")
    ap.add_argument("--swap-shed-mib", type=float, default=64.0, help="Shed local CPU sidecar above swap delta (MiB)")
    ap.add_argument("--strict-zero-swap", action="store_true", help="Use absolute swap > 64 MiB instead of delta")
    ap.add_argument("--max-gpu-slowdown-pct", type=float, default=None, help="Max concurrent GPU slowdown budget (%%)")
    ap.add_argument("--strict-coexistence", action="store_true", help="Enable strict 1.7%% / 2G+1C / fail-closed safety mode")
    ap.add_argument("--thermal-lockout-file", default="", help="Read-only thermal lockout sentinel path")
    ap.add_argument("--enable-sidecar-output-guard", action="store_true", help="Buffer and check CPU JSON and SSE responses before forwarding")

    ap.add_argument("--strict-sidecar-contract", action="store_true",
                    help="Also check declared tools and supported response schemas on buffered CPU replies")

    # OpenCode emitter
    ap.add_argument("--emit-opencode", metavar="OUT_PATH", default="", help="Write opencode.json ('-' for stdout)")
    ap.add_argument("--opencode-legacy-key", action="store_true", help="Use legacy 'agent' key instead of 'agents'")
    args = ap.parse_args(argv)

    if args.gpu_max_conc is None:
        args.gpu_max_conc = 2 if args.strict_coexistence else 4
    if args.cpu_max_conc is None:
        args.cpu_max_conc = 1 if args.strict_coexistence else 2
    if args.max_gpu_slowdown_pct is None:
        args.max_gpu_slowdown_pct = 1.7

    if args.emit_opencode:
        cfg_obj = generate_opencode_config(
            router_url=f"http://{args.host}:{args.port}/v1",
            enable_mesh=args.enable_tailnet_mesh,
            agents_key="agent" if args.opencode_legacy_key else "agents",
        )
        txt = json.dumps(cfg_obj, indent=2) + "\n"
        if args.emit_opencode == "-":
            sys.stdout.write(txt)
        else:
            with open(args.emit_opencode, "w", encoding="utf-8") as f:
                f.write(txt)
            print(f"Wrote OpenCode configuration to {args.emit_opencode}")
        return 0

    toml_cfg = load_kettle_toml(args.kettle_config)
    thermal_shed = args.thermal_shed_c
    if "trueline.thermal_abort_c" in toml_cfg:
        # Stay at least 2.0 C below kettle-serve's hard exit(2) thermal gate!
        thermal_shed = min(thermal_shed, float(toml_cfg["trueline.thermal_abort_c"]) - 2.0)

    host_limit = 0.0
    if args.host_profile == "cometlake-ddr4":
        host_limit = 80.0
    elif args.host_profile == "raptorlake-ddr4":
        host_limit = 85.0
    lockout_path = args.thermal_lockout_file or ("/run/kettle/thermal_lockout" if args.strict_coexistence else "")

    gov_cfg = GovernorConfig(
        thermal_soft_c=thermal_shed - 2.0,
        thermal_shed_c=thermal_shed,
        thermal_recover_c=thermal_shed - 4.0,
        swap_shed_mib=args.swap_shed_mib,
        strict_zero_swap=args.strict_zero_swap,
        max_gpu_slowdown_pct=args.max_gpu_slowdown_pct,
        sidecar_prompt_cap_full=args.sidecar_max_prompt,
        strict_coexistence=args.strict_coexistence,
        host_thermal_limit_c=host_limit,
        thermal_lockout_file=lockout_path,
        enable_sidecar_output_guard=args.enable_sidecar_output_guard or args.strict_coexistence,
        strict_sidecar_contract=args.strict_sidecar_contract,
    )
    slots = build_slots_from_args(args, toml_cfg)
    router = KettleRouterCore(slots=slots, gov_cfg=gov_cfg, enable_mesh=args.enable_tailnet_mesh)
    router.start()

    srv = ThreadingKettleHTTPServer((args.host, args.port), router)
    print("=== UsualKettle Dual-Bus OpenAI Router (kettle-router) ===")
    print(f"Listen:       http://{args.host}:{args.port}/v1  (/v1/models, /v1/health, /metrics)")
    print(f"Tailnet mesh: {'ENABLED (raptorlake-ddr4 + cometlake-ddr4 + 2020 iMac)' if args.enable_tailnet_mesh else 'LOCAL ONLY'}")
    for sid, sl in slots.items():
        print(f"  [{sid:15s}] {sl.base_url:28s} bus={sl.bus:3s} model={sl.native_model_id}")
    print(
        f"Governor:     state={router.state.name} | shed>{gov_cfg.thermal_shed_c:.1f}C | "
        f"swap_delta>{gov_cfg.swap_shed_mib:.0f}MiB | max_gpu_dip={gov_cfg.max_gpu_slowdown_pct:.1f}%"
    )
    sys.stdout.flush()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down kettle-router...")
    finally:
        router.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
