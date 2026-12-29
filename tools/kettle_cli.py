#!/usr/bin/env python3
"""UsualKettle TrueLine v3 Zero-Config CLI (kettle doctor | kettle tune | kettle top).

100% Python stdlib (Python 3.8-3.13+), zero third-party dependencies.
Works out-of-the-box on Linux (Intel hybrid 12th-14th Gen, homogeneous 10th-11th Gen,
AMD Zen) and macOS (Intel & Apple Silicon).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import ctypes
import dataclasses
import http.client
import http.server
import json
import os
import platform
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import unittest
import urllib.parse
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

try:
    import termios
    import tty
    HAS_TERMIOS = True
except ImportError:
    HAS_TERMIOS = False


# ---------------------------------------------------------------------------
# Constants & ABI Definitions
# ---------------------------------------------------------------------------

VERSION = "2.5.0"
KETTLE_SHM_PATH = "/dev/shm/kettle_gpu_gate_v1"
KETTLE_SHM_MAGIC = 0x4B4554544C474154  # "KETTLGAT" (include/kettle/gpu_quiet_gate.hpp)
KETTLE_SHM_SIZE = 256
DEFAULT_PROFILE_PATH = "~/.config/usualkettle/profile.toml"

SPARK_UNICODE = " ▁▂▃▄▅▆▇█"
SPARK_ASCII = " .:-=+*#@"


# ---------------------------------------------------------------------------
# ANSI Terminal Styling (auto-disables on NO_COLOR / non-TTY / --no-color)
# ---------------------------------------------------------------------------

class Style:
    def __init__(self, enabled: bool = True, ascii_only: bool = False) -> None:
        self.enabled = enabled
        self.ascii_only = ascii_only

    def _w(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, t: str) -> str:
        return self._w("1", t)

    def dim(self, t: str) -> str:
        return self._w("2", t)

    def green(self, t: str) -> str:
        return self._w("32", t)

    def bold_green(self, t: str) -> str:
        return self._w("1;32", t)

    def yellow(self, t: str) -> str:
        return self._w("33", t)

    def bold_yellow(self, t: str) -> str:
        return self._w("1;33", t)

    def red(self, t: str) -> str:
        return self._w("31", t)

    def bold_red(self, t: str) -> str:
        return self._w("1;31", t)

    def cyan(self, t: str) -> str:
        return self._w("36", t)

    def bold_cyan(self, t: str) -> str:
        return self._w("1;36", t)

    def badge(self, status: str) -> str:
        st = status.upper()
        if st == "PASS":
            return self.bold_green("[PASS]")
        if st == "WARN":
            return self.bold_yellow("[WARN]")
        if st in ("FAIL", "FIX"):
            return self.bold_red(f"[{st:4s}]")
        return self.cyan(f"[{st:4s}]")


def make_style(no_color: bool = False, ascii_only: bool = False, stream: Any = None) -> Style:
    out = sys.stdout if stream is None else stream
    is_tty = hasattr(out, "isatty") and out.isatty()
    env_no_color = os.environ.get("NO_COLOR", "") != "" or os.environ.get("TERM", "") == "dumb"
    return Style(enabled=(is_tty and not no_color and not env_no_color), ascii_only=ascii_only)


_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def visible_len(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


def truncate_ansi(s: str, max_width: int) -> str:
    """Truncates a string with ANSI SGR sequences to max_width visible chars safely."""
    if max_width <= 0:
        return ""
    out: List[str] = []
    vis = 0
    pos = 0
    had_ansi = False
    for m in _ANSI_RE.finditer(s):
        chunk = s[pos:m.start()]
        if chunk:
            take = min(len(chunk), max_width - vis)
            out.append(chunk[:take])
            vis += take
            if vis >= max_width:
                break
        out.append(m.group(0))
        had_ansi = True
        pos = m.end()
    if vis < max_width and pos < len(s):
        chunk = s[pos:]
        take = min(len(chunk), max_width - vis)
        out.append(chunk[:take])
    if had_ansi:
        out.append("\033[0m")
    return "".join(out)


def pad_ansi(s: str, width: int) -> str:
    vlen = visible_len(s)
    if vlen > width:
        return truncate_ansi(s, width)
    if vlen == width:
        return s
    return s + (" " * (width - vlen))


# ---------------------------------------------------------------------------
# CPU List, Hex Affinity Mask & Flat TOML Utilities
# ---------------------------------------------------------------------------

def parse_cpu_list(raw: str) -> List[int]:
    out: Set[int] = set()
    s = (raw or "").strip()
    if not s:
        return []
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            try:
                lo, hi = int(lo_s), int(hi_s)
                for c in range(lo, hi + 1):
                    if c >= 0:
                        out.add(c)
            except ValueError:
                continue
        else:
            try:
                c = int(tok)
                if c >= 0:
                    out.add(c)
            except ValueError:
                continue
    return sorted(out)


def format_cpu_list(cpus: List[int]) -> str:
    if not cpus:
        return ""
    s = sorted(set(c for c in cpus if c >= 0))
    parts: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[j] + 1:
            j += 1
        if j > i + 1:
            parts.append(f"{s[i]}-{s[j]}")
        elif j == i + 1:
            parts.append(f"{s[i]},{s[j]}")
        else:
            parts.append(str(s[i]))
        i = j + 1
    return ",".join(parts)


def format_cpu_mask_hex(cpus: List[int]) -> str:
    val = 0
    for c in cpus:
        if c >= 0:
            val |= (1 << c)
    return hex(val)


def mask_hex_to_cpus(mask_str: str) -> List[int]:
    s = (mask_str or "").strip().lower()
    if not s:
        return []
    try:
        val = int(s, 16)
    except ValueError:
        return []
    out: List[int] = []
    bit = 0
    while val > 0:
        if val & 1:
            out.append(bit)
        val >>= 1
        bit += 1
    return out


def parse_kettle_toml_text(text: str) -> Dict[str, str]:
    """Flat section.key parser compatible with src/serve/main.cpp & kettle_router.py."""
    out: Dict[str, str] = {}
    section = ""
    for raw in text.splitlines():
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
        key = f"{section}.{k.strip()}" if section else k.strip()
        out[key] = val
    return out


def load_kettle_toml(path: str) -> Dict[str, str]:
    expanded = os.path.expanduser(path or "")
    if not expanded or not os.path.isfile(expanded):
        return {}
    try:
        with open(expanded, "r", encoding="utf-8", errors="replace") as f:
            return parse_kettle_toml_text(f.read())
    except OSError:
        return {}


def read_first_line(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.readline().strip()
    except OSError:
        return ""


def parse_cache_size_bytes(raw: str) -> int:
    s = (raw or "").strip().upper()
    if not s:
        return 0
    mult = 1
    if s.endswith("K"):
        mult = 1024
        s = s[:-1]
    elif s.endswith("M"):
        mult = 1024 * 1024
        s = s[:-1]
    elif s.endswith("G"):
        mult = 1024 * 1024 * 1024
        s = s[:-1]
    try:
        return int(s) * mult
    except ValueError:
        return 0


# ---------------------------------------------------------------------------
# macOS Native Zero-Fork ctypes Bridge (sysctl, Mach VM/CPU, AppleSMC)
# ---------------------------------------------------------------------------

class _SmcVers(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint8), ("minor", ctypes.c_uint8),
        ("build", ctypes.c_uint8), ("reserved", ctypes.c_uint8),
        ("release", ctypes.c_uint16),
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
        ("key", ctypes.c_uint32), ("vers", _SmcVers),
        ("pLimitData", _SmcPLimit), ("keyInfo", _SmcKeyInfo),
        ("result", ctypes.c_uint8), ("status", ctypes.c_uint8),
        ("data8", ctypes.c_uint8), ("pad0", ctypes.c_uint8),
        ("data32", ctypes.c_uint32), ("bytes", ctypes.c_uint8 * 32),
    ]


class MacNativeBridge:
    """Zero-subprocess macOS sensor bridge (immune to Spotlight/backupd I/O locks)."""

    def __init__(self) -> None:
        self.libc: Any = None
        self.iokit: Any = None
        if platform.system().lower() != "darwin":
            return
        try:
            self.libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            self.libc.mach_host_self.restype = ctypes.c_uint
            self.libc.mach_task_self.restype = ctypes.c_uint
            self.libc.vm_deallocate.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_size_t]
        except Exception:
            self.libc = None
        try:
            self.iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
            self.iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
            self.iokit.IOServiceMatching.restype = ctypes.c_void_p
            self.iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint, ctypes.c_void_p]
            self.iokit.IOServiceGetMatchingService.restype = ctypes.c_uint
            self.iokit.IOServiceOpen.argtypes = [
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)
            ]
            self.iokit.IOServiceOpen.restype = ctypes.c_int
            self.iokit.IOObjectRelease.argtypes = [ctypes.c_uint]
            self.iokit.IOServiceClose.argtypes = [ctypes.c_uint]
            self.iokit.IOConnectCallStructMethod.argtypes = [
                ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ]
            self.iokit.IOConnectCallStructMethod.restype = ctypes.c_int
        except Exception:
            self.iokit = None

    def sysctl_str(self, name: str) -> str:
        if self.libc is None:
            return ""
        sz = ctypes.c_size_t(0)
        bname = name.encode("ascii")
        if self.libc.sysctlbyname(bname, None, ctypes.byref(sz), None, 0) != 0 or sz.value == 0:
            return ""
        buf = ctypes.create_string_buffer(sz.value)
        if self.libc.sysctlbyname(bname, buf, ctypes.byref(sz), None, 0) != 0:
            return ""
        return buf.value.decode("utf-8", errors="replace").strip()

    def sysctl_int(self, name: str, default: int = 0) -> int:
        if self.libc is None:
            return default
        sz = ctypes.c_size_t(8)
        buf = ctypes.create_string_buffer(8)
        bname = name.encode("ascii")
        if self.libc.sysctlbyname(bname, buf, ctypes.byref(sz), None, 0) != 0:
            return default
        if sz.value == 4:
            return int(struct.unpack_from("<i", buf.raw, 0)[0])
        if sz.value == 8:
            return int(struct.unpack_from("<q", buf.raw, 0)[0])
        return default

    def read_mem_swap(self) -> Tuple[float, float, float]:
        """Returns (ram_total_gib, ram_avail_gib, swap_used_mib)."""
        if self.libc is None:
            return 0.0, 0.0, 0.0
        total_b = self.sysctl_int("hw.memsize", 0)
        total_gib = total_b / float(1024 ** 3) if total_b > 0 else 0.0

        avail_gib = total_gib * 0.5
        try:
            page_sz = ctypes.c_size_t(0)
            host = self.libc.mach_host_self()
            self.libc.host_page_size(host, ctypes.byref(page_sz))
            vm_buf = (ctypes.c_uint32 * 64)()
            cnt = ctypes.c_uint(38)  # HOST_VM_INFO64_COUNT
            if self.libc.host_statistics64(host, 4, vm_buf, ctypes.byref(cnt)) == 0 and page_sz.value > 0:
                free_c = vm_buf[0]
                inact_c = vm_buf[2]
                purge_c = vm_buf[20]
                spec_c = vm_buf[24]
                avail_gib = float(free_c + inact_c + purge_c + spec_c) * page_sz.value / float(1024 ** 3)
        except Exception:
            pass

        swap_mib = 0.0
        try:
            buf = ctypes.create_string_buffer(32)
            sz = ctypes.c_size_t(32)
            if self.libc.sysctlbyname(b"vm.swapusage", buf, ctypes.byref(sz), None, 0) == 0:
                _, _, used_b = struct.unpack_from("<QQQ", buf.raw, 0)
                swap_mib = used_b / float(1024 ** 2)
        except Exception:
            pass
        return total_gib, avail_gib, swap_mib

    def read_cpu_temp_c(self) -> float:
        if self.iokit is None or self.libc is None:
            return -1.0

        def fourcc(s: str) -> int:
            b = s.encode("ascii")
            return (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3]

        conn = ctypes.c_uint(0)
        opened = False
        try:
            matching = self.iokit.IOServiceMatching(b"AppleSMC")
            if not matching:
                return -1.0
            svc = self.iokit.IOServiceGetMatchingService(0, matching)
            if not svc:
                return -1.0
            rc = self.iokit.IOServiceOpen(svc, self.libc.mach_task_self(), 0, ctypes.byref(conn))
            self.iokit.IOObjectRelease(svc)
            if rc != 0:
                return -1.0
            opened = True

            for key_name in ("TCXC", "TC0P", "TC0D", "TC0E", "TC0F", "Tp09", "Tp0T"):
                inp = _SmcKeyData()
                out = _SmcKeyData()
                out_sz = ctypes.c_size_t(ctypes.sizeof(out))
                inp.key = fourcc(key_name)
                inp.data8 = 9  # SMC_CMD_READ_KEYINFO
                if (
                    self.iokit.IOConnectCallStructMethod(
                        conn, 2, ctypes.byref(inp), ctypes.sizeof(inp),
                        ctypes.byref(out), ctypes.byref(out_sz),
                    ) != 0
                    or out.keyInfo.dataSize == 0
                ):
                    continue
                dtype = out.keyInfo.dataType
                dsize = out.keyInfo.dataSize
                inp.keyInfo.dataSize = dsize
                inp.data8 = 5  # SMC_CMD_READ_BYTES
                out2 = _SmcKeyData()
                out_sz2 = ctypes.c_size_t(ctypes.sizeof(out2))
                if (
                    self.iokit.IOConnectCallStructMethod(
                        conn, 2, ctypes.byref(inp), ctypes.sizeof(inp),
                        ctypes.byref(out2), ctypes.byref(out_sz2),
                    ) != 0
                ):
                    continue
                raw = bytes(out2.bytes[:4])
                val = -1.0
                if dtype == fourcc("sp78") and dsize == 2:
                    val = struct.unpack(">h", raw[:2])[0] / 256.0
                elif dtype == fourcc("flt ") and dsize == 4:
                    val = struct.unpack("<f", raw)[0]
                if 10.0 < val < 130.0:
                    return float(val)
        except Exception:
            return -1.0
        finally:
            if opened and conn.value:
                try:
                    self.iokit.IOServiceClose(conn)
                except Exception:
                    pass
        return -1.0

    def read_per_cpu_ticks(self) -> Dict[int, Tuple[int, int]]:
        """Returns {cpu_id: (busy_ticks, total_ticks)} via Mach host_processor_info."""
        if self.libc is None:
            return {}
        ncpu = ctypes.c_uint(0)
        info = ctypes.POINTER(ctypes.c_int)()
        cnt = ctypes.c_uint(0)
        try:
            rc = self.libc.host_processor_info(
                self.libc.mach_host_self(), 2, ctypes.byref(ncpu), ctypes.byref(info), ctypes.byref(cnt)
            )
            if rc != 0:
                return {}
            out: Dict[int, Tuple[int, int]] = {}
            for i in range(ncpu.value):
                u = int(info[i * 4 + 0])
                s = int(info[i * 4 + 1])
                idl = int(info[i * 4 + 2])
                ni = int(info[i * 4 + 3])
                busy = u + s + ni
                out[i] = (busy, busy + idl)
            self.libc.vm_deallocate(
                self.libc.mach_task_self(), ctypes.cast(info, ctypes.c_void_p), cnt.value * 4
            )
            return out
        except Exception:
            return {}


_MAC_BRIDGE = MacNativeBridge()


# ---------------------------------------------------------------------------
# Hardware Topology, ISA, MSR 0x1A4, RDPMC, IRQ, THP & Thermal Discovery
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class LogicalCpuInfo:
    logical_id: int
    physical_core_id: int
    kind: str  # "P" or "E"
    is_primary_smt: bool
    max_freq_khz: int = 0


@dataclasses.dataclass
class GpuIrqInfo:
    irq: int
    driver: str
    affinity_cpus: List[int]
    total_count: int = 0


@dataclasses.dataclass
class ShmGateSnapshot:
    present: bool = False
    valid_magic: bool = False
    tsc_hz: int = 3_000_000_000
    quiet_deadline_tsc: int = 0
    producer_epochs: int = 0
    consumer_pauses: int = 0
    consumer_paused_tsc: int = 0
    paused_ms: float = 0.0


def unpack_shm_gate_bytes(raw: bytes) -> ShmGateSnapshot:
    if len(raw) < KETTLE_SHM_SIZE:
        return ShmGateSnapshot(present=False)
    magic, tsc_hz = struct.unpack_from("<QQ", raw, 0)
    if magic != KETTLE_SHM_MAGIC:
        return ShmGateSnapshot(present=True, valid_magic=False)
    deadline_tsc = struct.unpack_from("<Q", raw, 64)[0]
    epochs = struct.unpack_from("<Q", raw, 128)[0]
    pauses, paused_tsc = struct.unpack_from("<QQ", raw, 192)
    eff_hz = tsc_hz if tsc_hz > 100_000_000 else 3_000_000_000
    paused_ms = (paused_tsc / float(eff_hz)) * 1000.0
    return ShmGateSnapshot(
        present=True,
        valid_magic=True,
        tsc_hz=eff_hz,
        quiet_deadline_tsc=deadline_tsc,
        producer_epochs=epochs,
        consumer_pauses=pauses,
        consumer_paused_tsc=paused_tsc,
        paused_ms=paused_ms,
    )


def read_shm_gate(path: str = KETTLE_SHM_PATH) -> ShmGateSnapshot:
    if not path or not os.path.exists(path):
        return ShmGateSnapshot(present=False)
    try:
        with open(path, "rb") as f:
            raw = f.read(KETTLE_SHM_SIZE)
        return unpack_shm_gate_bytes(raw)
    except OSError:
        return ShmGateSnapshot(present=True, valid_magic=False)


@dataclasses.dataclass
class SystemProfile:
    hostname: str = ""
    os_name: str = ""
    arch: str = ""
    cpu_model: str = "Unknown CPU"
    is_hybrid: bool = False
    physical_p_cores: int = 1
    physical_e_cores: int = 0
    logical_threads: int = 1
    cpus: List[LogicalCpuInfo] = dataclasses.field(default_factory=list)
    isa: Set[str] = dataclasses.field(default_factory=set)
    l1d_p_kib: int = 0
    l1d_e_kib: int = 0
    l2_p_kib: int = 0
    l2_e_cluster_kib: int = 0
    l3_mib: float = 0.0
    sram_total_mib: float = 0.0
    dram_type: str = "Unknown"
    dram_speed_mts: int = 0
    dram_channels_hint: str = ""
    dram_source: str = "heuristic"
    lockdown_mode: str = "none"
    msr_readable: bool = False
    msr_1a4_values: Dict[int, int] = dataclasses.field(default_factory=dict)
    msr_note: str = ""
    perf_paranoid: Optional[int] = None
    rdpmc_mode: Optional[int] = None
    pmu_core_type: Optional[int] = None
    umwait_max_time: Optional[int] = None
    thp_mode: str = "unknown"
    anon_hugepages_mib: float = 0.0
    hugepages_total: int = 0
    governor: str = "unknown"
    rapl_pl1_w: float = -1.0
    rapl_pl2_w: float = -1.0
    pkg_temp_c: float = -1.0
    max_core_temp_c: float = -1.0
    throttle_count: int = 0
    ram_total_gib: float = 0.0
    ram_avail_gib: float = 0.0
    swap_total_mib: float = 0.0
    swap_used_mib: float = 0.0
    gpu_names: List[str] = dataclasses.field(default_factory=list)
    gpu_server_detected: bool = False
    gpu_process_desc: str = ""
    gpu_irqs: List[GpuIrqInfo] = dataclasses.field(default_factory=list)
    shm_gate: ShmGateSnapshot = dataclasses.field(default_factory=ShmGateSnapshot)
    reserved_cpus: List[int] = dataclasses.field(default_factory=list)

    def kernel_tier(self) -> str:
        if "gfni" in self.isa and "avx_vnni" in self.isa:
            return "gfni-vnni"
        if "avx_vnni" in self.isa:
            return "avx-vnni"
        if "avx2" in self.isa and "fma" in self.isa:
            return "avx2-fma"
        if "neon" in self.isa:
            return "neon"
        return "scalar"

    def primary_p_cpus(self, exclude_reserved: bool = True) -> List[int]:
        res = set(self.reserved_cpus) if exclude_reserved else set()
        return sorted(
            c.logical_id for c in self.cpus
            if c.is_primary_smt and c.kind == "P" and c.logical_id not in res
        )

    def primary_e_cpus(self, exclude_reserved: bool = True) -> List[int]:
        res = set(self.reserved_cpus) if exclude_reserved else set()
        return sorted(
            c.logical_id for c in self.cpus
            if c.is_primary_smt and c.kind == "E" and c.logical_id not in res
        )

    def all_non_reserved_physical_cpus(self, exclude_reserved: bool = True) -> List[int]:
        return sorted(self.primary_p_cpus(exclude_reserved) + self.primary_e_cpus(exclude_reserved))

    def physical_core_siblings(self, cpu_ids: List[int]) -> Set[int]:
        phys_ids = {c.physical_core_id for c in self.cpus if c.logical_id in set(cpu_ids)}
        return {c.logical_id for c in self.cpus if c.physical_core_id in phys_ids}


def compute_reserved_cpus(prof: SystemProfile, coexist: bool = True) -> List[int]:
    if not coexist or not prof.cpus:
        return []
    res: List[int] = []
    if prof.is_hybrid:
        e_ids = sorted(c.logical_id for c in prof.cpus if c.kind == "E" and c.is_primary_smt)
        p_phys = sorted({c.physical_core_id for c in prof.cpus if c.kind == "P" and c.is_primary_smt})
        if len(e_ids) >= 8:
            res.extend(e_ids[-4:])
        elif len(e_ids) >= 4:
            res.extend(e_ids[-2:])
        if prof.physical_p_cores >= 8 and p_phys:
            last_p = p_phys[-1]
            res.extend(c.logical_id for c in prof.cpus if c.kind == "P" and c.physical_core_id == last_p)
        if res:
            return sorted(set(res))

    total_phys = prof.physical_p_cores + prof.physical_e_cores
    if total_phys >= 4:
        first_phys = None
        for c in sorted(prof.cpus, key=lambda x: x.logical_id):
            if c.is_primary_smt:
                first_phys = c.physical_core_id
                break
        if first_phys is not None:
            res.extend(c.logical_id for c in prof.cpus if c.physical_core_id == first_phys)
    return sorted(set(res))


def compute_safe_max_rss_gib(ram_avail_gib: float, gpu_present: bool) -> float:
    headroom = 3.5 if gpu_present else 2.5
    raw = ram_avail_gib - headroom
    if raw <= 0.0:
        return 0.0
    return int(raw * 2.0) / 2.0


def read_linux_package_temp_c(root: str = "") -> Tuple[float, float]:
    """Return the hottest package / CPU guard and the hottest core in C."""
    hwmon_root = os.path.join(root, "sys/class/hwmon") if root else "/sys/class/hwmon"
    pkg_temp = -1.0
    smm_cpu = -1.0
    smm_seen = False
    max_core = -1.0
    if os.path.isdir(hwmon_root):
        for entry in sorted(os.listdir(hwmon_root)):
            base = os.path.join(hwmon_root, entry)
            hname = read_first_line(os.path.join(base, "name"))
            if hname == "dell_smm":
                smm_seen = True
            elif hname not in ("coretemp", "k10temp", "zenpower"):
                continue
            try:
                sensor_names = os.listdir(base)
            except OSError:
                continue
            for fname in sorted(sensor_names):
                if not (fname.startswith("temp") and fname.endswith("_input")):
                    continue
                idx_s = fname[4:-6]
                if not idx_s.isdigit():
                    continue
                idx = int(idx_s)
                inp = os.path.join(base, fname)
                raw_v = read_first_line(inp)
                try:
                    c = int(raw_v) / 1000.0
                except ValueError:
                    continue
                lbl = read_first_line(os.path.join(base, f"temp{idx}_label"))
                if hname == "dell_smm":
                    if lbl == "CPU":
                        smm_cpu = max(smm_cpu, c)
                    continue
                if c > max_core:
                    max_core = c
                if ("Package" in lbl or "Tctl" in lbl or "Tdie" in lbl) and c > 0.0:
                    pkg_temp = max(pkg_temp, c)
    if pkg_temp < 0.0:
        therm_root = os.path.join(root, "sys/class/thermal") if root else "/sys/class/thermal"
        if os.path.isdir(therm_root):
            for entry in sorted(os.listdir(therm_root)):
                base = os.path.join(therm_root, entry)
                if read_first_line(os.path.join(base, "type")) == "x86_pkg_temp":
                    try:
                        pkg_temp = max(pkg_temp, int(read_first_line(os.path.join(base, "temp"))) / 1000.0)
                    except ValueError:
                        pass
    if max_core < 0.0 and pkg_temp >= 0.0:
        max_core = pkg_temp
    if pkg_temp <= 0 or (smm_seen and smm_cpu <= 0):
        return -1.0, max_core
    return max(pkg_temp, smm_cpu), max_core


def read_current_temp_c() -> float:
    if platform.system().lower() == "darwin":
        return _MAC_BRIDGE.read_cpu_temp_c()
    pkg, _ = read_linux_package_temp_c()
    return pkg


def e8_allowed_on_host(prof: SystemProfile) -> bool:
    return prof.kernel_tier() == "gfni-vnni"


def recommended_quants(prof: SystemProfile, max_rss: float) -> Tuple[str, str, str]:
    """Return (primary, balanced, fast). KLAT_E8_128 is banned off GFNI+AVX-VNNI hosts."""
    if not e8_allowed_on_host(prof):
        if prof.kernel_tier() == "avx2-fma":
            return "Q3_K_M", "Q3_K_M", "Q3_K_M"
        return "KQ3S_64", "KQ3S_64", "KQ3S_64"
    if max_rss < 16.0 or str(prof.dram_type).startswith("DDR4"):
        return "KLAT_E8_128", "KQ3S_64", "KLAT_E8_128"
    return "KQ3S_64", "KLAT_E8_128", "KLAT_E8_128"


def default_thermal_limit_c() -> float:
    return 78.0


def read_kettle_cgroup_limits(root: str = "") -> Dict[str, str]:
    bases = [
        os.path.join(root, "sys/fs/cgroup/system.slice/usualkettle.service") if root else "/sys/fs/cgroup/system.slice/usualkettle.service",
        os.path.join(root, "sys/fs/cgroup/usualkettle.service") if root else "/sys/fs/cgroup/usualkettle.service",
    ]
    out: Dict[str, str] = {}
    for base in bases:
        if not os.path.isdir(base):
            continue
        for key in ("memory.max", "memory.swap.max", "memory.current", "memory.swap.current"):
            path = os.path.join(base, key)
            if os.path.isfile(path):
                out[key] = read_first_line(path)
        if out:
            out["cgroup_path"] = base
            break
    return out


def _probe_linux_dram_readonly(prof: SystemProfile, root: str = "") -> None:
    p = lambda rel: os.path.join(root, rel.lstrip("/")) if root else rel

    dmi_dir = p("/sys/firmware/dmi/entries")
    populated_dimms = 0
    best_mts = 0
    mem_type_str = ""
    if os.path.isdir(dmi_dir):
        for entry in sorted(os.listdir(dmi_dir)):
            if not entry.startswith("17-"):
                continue
            raw_p = os.path.join(dmi_dir, entry, "raw")
            if not os.access(raw_p, os.R_OK):
                continue
            try:
                with open(raw_p, "rb") as f:
                    data = f.read(96)
                if len(data) < 0x17:
                    continue
                sz_mb = struct.unpack_from("<H", data, 0x0C)[0]
                if sz_mb == 0 or sz_mb == 0xFFFF:
                    continue
                populated_dimms += 1
                mtype = data[0x12]
                mtype_map = {0x18: "DDR3", 0x1A: "DDR4", 0x1E: "LPDDR4", 0x22: "DDR5", 0x23: "LPDDR5"}
                if mtype in mtype_map:
                    mem_type_str = mtype_map[mtype]
                spd = struct.unpack_from("<H", data, 0x15)[0]
                cfg_spd = struct.unpack_from("<H", data, 0x20)[0] if len(data) >= 0x22 else spd
                mts = cfg_spd if cfg_spd > 0 else spd
                if mts == 0xFFFF and len(data) >= 0x58:
                    mts = struct.unpack_from("<I", data, 0x54)[0]
                if mts > best_mts:
                    best_mts = mts
            except OSError:
                continue

    if mem_type_str:
        prof.dram_type = mem_type_str
        prof.dram_speed_mts = best_mts
        prof.dram_channels_hint = f"{populated_dimms} DIMM(s)" if populated_dimms else ""
        prof.dram_source = "smbios-type17"
        return

    edac_dir = p("/sys/devices/system/edac/mc")
    if os.path.isdir(edac_dir):
        for mc in sorted(os.listdir(edac_dir)):
            if not mc.startswith("mc"):
                continue
            mc_p = os.path.join(edac_dir, mc)
            for sub in sorted(os.listdir(mc_p)):
                mt = read_first_line(os.path.join(mc_p, sub, "dimm_mem_type"))
                if "DDR5" in mt:
                    prof.dram_type = "DDR5"
                    prof.dram_source = "edac-sysfs"
                    return
                if "DDR4" in mt:
                    prof.dram_type = "DDR4"
                    prof.dram_source = "edac-sysfs"
                    return

    imc0 = os.path.isdir(p("/sys/bus/event_source/devices/uncore_imc_free_running_0"))
    imc1 = os.path.isdir(p("/sys/bus/event_source/devices/uncore_imc_free_running_1"))
    if imc0 and imc1:
        prof.dram_channels_hint = "Dual-Channel Intel IMC PMU"
    elif imc0:
        prof.dram_channels_hint = "Single-Channel Intel IMC PMU"

    existing = load_kettle_toml(DEFAULT_PROFILE_PATH) if not root else {}
    peak_rd = float(existing.get("trueline.peak_read_gbps", existing.get("trueline.peak_dram_gbps", "0")) or 0.0)
    model_u = prof.cpu_model.upper()
    if peak_rd >= 50.0:
        prof.dram_type = "DDR5"
        prof.dram_source = f"profile ({peak_rd:.1f} GB/s)"
    elif 15.0 <= peak_rd < 50.0:
        prof.dram_type = "DDR4"
        prof.dram_source = f"profile ({peak_rd:.1f} GB/s)"
    elif any(tag in model_u for tag in ("-10", "-11", "RYZEN 5 5", "RYZEN 7 5", "RYZEN 9 5")):
        prof.dram_type = "DDR4"
        prof.dram_source = "cpu-imc-gen"
    elif any(tag in model_u for tag in ("RYZEN 5 7", "RYZEN 7 7", "RYZEN 9 7", "RYZEN 9 9", "ULTRA ")):
        prof.dram_type = "DDR5"
        prof.dram_source = "cpu-imc-gen"
    elif any(tag in model_u for tag in ("-12", "-13", "-14")):
        prof.dram_type = "DDR4/DDR5 (Alder/Raptor IMC)"
        prof.dram_source = "cpu-imc-gen (run 'kettle tune' to measure)"


def _probe_linux_msr_readonly(prof: SystemProfile, sample_cpus: List[int], root: str = "") -> None:
    p = lambda rel: os.path.join(root, rel.lstrip("/")) if root else rel
    lk_raw = read_first_line(p("/sys/kernel/security/lockdown"))
    m = re.search(r"\[([^\]]+)\]", lk_raw)
    prof.lockdown_mode = m.group(1) if m else (lk_raw or "none")

    targets = sample_cpus[:4] if sample_cpus else [0]
    msr0 = p(f"/dev/cpu/{targets[0]}/msr")
    if not os.path.exists(msr0):
        prof.msr_readable = False
        prof.msr_note = "/dev/cpu/*/msr device node not loaded (modprobe msr not active)"
        return
    if not os.access(msr0, os.R_OK):
        prof.msr_readable = False
        prof.msr_note = f"/dev/cpu/*/msr present (read requires CAP_SYS_RAWIO/root; lockdown={prof.lockdown_mode})"
        return

    vals: Dict[int, int] = {}
    for cid in targets:
        mp = p(f"/dev/cpu/{cid}/msr")
        try:
            fd = os.open(mp, os.O_RDONLY)
            try:
                raw8 = os.pread(fd, 8, 0x1A4)
                if len(raw8) == 8:
                    vals[cid] = struct.unpack("<Q", raw8)[0]
            finally:
                os.close(fd)
        except OSError as exc:
            prof.msr_note = f"pread(0x1A4) blocked ({exc.strerror or exc})"
            break
    if vals:
        prof.msr_readable = True
        prof.msr_1a4_values = vals
        uniq = sorted({hex(v) for v in vals.values()})
        prof.msr_note = f"MSR 0x1A4 = {', '.join(uniq)} across CPUs {format_cpu_list(sorted(vals.keys()))}"


def _probe_linux_gpu_and_irqs(prof: SystemProfile, root: str = "") -> None:
    p = lambda rel: os.path.join(root, rel.lstrip("/")) if root else rel

    gpu_pci_irqs: Dict[int, str] = {}
    nv_gpus_dir = p("/proc/driver/nvidia/gpus")
    if os.path.isdir(nv_gpus_dir):
        for bdf in sorted(os.listdir(nv_gpus_dir)):
            info_p = os.path.join(nv_gpus_dir, bdf, "information")
            if os.path.isfile(info_p):
                try:
                    with open(info_p, "r", encoding="utf-8", errors="replace") as f:
                        for ln in f:
                            if ln.startswith("Model:"):
                                prof.gpu_names.append(ln.split(":", 1)[1].strip())
                            elif ln.startswith("IRQ:"):
                                irq_n = int(ln.split(":", 1)[1].strip())
                                if irq_n > 0:
                                    gpu_pci_irqs[irq_n] = "nvidia"
                except (OSError, ValueError):
                    pass

    pci_dir = p("/sys/bus/pci/devices")
    if os.path.isdir(pci_dir):
        for bdf in sorted(os.listdir(pci_dir)):
            base = os.path.join(pci_dir, bdf)
            cls = read_first_line(os.path.join(base, "class"))
            if not (cls.startswith("0x0300") or cls.startswith("0x0302")):
                continue
            vendor = read_first_line(os.path.join(base, "vendor")).lower()
            v_label = {"0x10de": "nvidia", "0x1002": "amdgpu", "0x8086": "intel-gfx"}.get(vendor, "gpu")
            if not prof.gpu_names and v_label != "intel-gfx":
                prof.gpu_names.append(f"{v_label.upper()} PCIe ({bdf})")
            irq_s = read_first_line(os.path.join(base, "irq"))
            try:
                irq_n = int(irq_s)
                if irq_n > 0 and irq_n not in gpu_pci_irqs and v_label in ("nvidia", "amdgpu"):
                    gpu_pci_irqs[irq_n] = v_label
            except ValueError:
                pass

    intr_p = p("/proc/interrupts")
    seen_irqs: Set[int] = set()
    if os.path.isfile(intr_p):
        try:
            with open(intr_p, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            n_cols = len(lines[0].split()) if lines else 0
            for ln in lines[1:]:
                parts = ln.split()
                if len(parts) < 2:
                    continue
                irq_tok = parts[0].rstrip(":")
                if not irq_tok.isdigit():
                    continue
                irq_num = int(irq_tok)
                tail = " ".join(parts[min(len(parts) - 1, n_cols + 1):]).lower()
                matched_drv = ""
                for drv in ("nvidia", "amdgpu", "nouveau"):
                    if drv in tail:
                        matched_drv = drv
                        break
                if not matched_drv and irq_num in gpu_pci_irqs:
                    matched_drv = gpu_pci_irqs[irq_num]
                if not matched_drv:
                    continue

                counts: List[int] = []
                for c_idx in range(1, min(len(parts), n_cols + 1)):
                    if parts[c_idx].isdigit():
                        counts.append(int(parts[c_idx]))
                    else:
                        break
                tot_cnt = sum(counts)

                eff_aff = read_first_line(p(f"/proc/irq/{irq_num}/effective_affinity_list"))
                smp_aff = read_first_line(p(f"/proc/irq/{irq_num}/smp_affinity_list"))
                aff_cpus = parse_cpu_list(eff_aff) or parse_cpu_list(smp_aff)
                if not aff_cpus and counts and tot_cnt > 0:
                    max_c = max(range(len(counts)), key=lambda idx: counts[idx])
                    aff_cpus = [max_c]

                prof.gpu_irqs.append(
                    GpuIrqInfo(irq=irq_num, driver=matched_drv, affinity_cpus=aff_cpus, total_count=tot_cnt)
                )
                seen_irqs.add(irq_num)
        except OSError:
            pass

    for irq_num, drv in sorted(gpu_pci_irqs.items()):
        if irq_num in seen_irqs:
            continue
        eff_aff = read_first_line(p(f"/proc/irq/{irq_num}/effective_affinity_list"))
        smp_aff = read_first_line(p(f"/proc/irq/{irq_num}/smp_affinity_list"))
        aff_cpus = parse_cpu_list(eff_aff) or parse_cpu_list(smp_aff)
        prof.gpu_irqs.append(GpuIrqInfo(irq=irq_num, driver=drv, affinity_cpus=aff_cpus))


def probe_system(coexist: bool = True, shm_path: str = KETTLE_SHM_PATH, linux_root: str = "") -> SystemProfile:
    prof = SystemProfile(
        hostname=platform.node() or "localhost",
        os_name="linux" if linux_root else platform.system().lower(),
        arch=platform.machine().lower(),
    )
    prof.shm_gate = read_shm_gate(shm_path)

    if prof.os_name == "linux":
        p = lambda rel: os.path.join(linux_root, rel.lstrip("/")) if linux_root else rel

        cpuinfo_p = p("/proc/cpuinfo")
        if os.path.isfile(cpuinfo_p):
            try:
                with open(cpuinfo_p, "r", encoding="utf-8", errors="replace") as f:
                    for ln in f:
                        if ":" not in ln:
                            continue
                        k, v = ln.split(":", 1)
                        ks = k.strip().lower()
                        vs = v.strip()
                        if ks == "model name" and prof.cpu_model == "Unknown CPU":
                            prof.cpu_model = vs
                        elif ks in ("flags", "features"):
                            toks = set(vs.lower().split())
                            flag_map = {
                                "sse4_2": "sse4.2", "avx": "avx", "avx2": "avx2",
                                "fma": "fma", "f16c": "f16c", "bmi1": "bmi1", "bmi2": "bmi2",
                                "avx_vnni": "avx_vnni", "avxvnni": "avx_vnni",
                                "gfni": "gfni", "waitpkg": "waitpkg", "clwb": "clwb",
                                "movdir64b": "movdir64b", "sha_ni": "sha_ni",
                                "avx512f": "avx512f", "amx_tile": "amx_tile", "asimd": "neon",
                            }
                            for raw_f, norm_f in flag_map.items():
                                if raw_f in toks:
                                    prof.isa.add(norm_f)
            except OSError:
                pass

        p_set = set(parse_cpu_list(read_first_line(p("/sys/devices/cpu_core/cpus"))))
        e_set = set(parse_cpu_list(read_first_line(p("/sys/devices/cpu_atom/cpus"))))
        online = parse_cpu_list(read_first_line(p("/sys/devices/system/cpu/online")))
        if not online:
            online = list(range(os.cpu_count() or 1))

        max_freq_seen = 0
        unique_l2: Dict[int, int] = {}
        unique_l3: Dict[int, int] = {}

        for cid in online:
            base = p(f"/sys/devices/system/cpu/cpu{cid}")
            core_s = read_first_line(os.path.join(base, "topology/core_id"))
            phys_id = int(core_s) if core_s.isdigit() else cid
            sibs = parse_cpu_list(read_first_line(os.path.join(base, "topology/thread_siblings_list")))
            is_primary = (not sibs) or (cid == sibs[0])
            mf_s = read_first_line(os.path.join(base, "cpufreq/cpuinfo_max_freq"))
            mf = int(mf_s) if mf_s.isdigit() else 0
            if mf > max_freq_seen:
                max_freq_seen = mf
            kind = "E" if (cid in e_set and cid not in p_set) else "P"
            prof.cpus.append(LogicalCpuInfo(cid, phys_id, kind, is_primary, mf))

            for idx in range(4):
                cdir = os.path.join(base, f"cache/index{idx}")
                if not os.path.isdir(cdir):
                    continue
                lvl = read_first_line(os.path.join(cdir, "level"))
                ctype = read_first_line(os.path.join(cdir, "type"))
                cbytes = parse_cache_size_bytes(read_first_line(os.path.join(cdir, "size")))
                shared = parse_cpu_list(read_first_line(os.path.join(cdir, "shared_cpu_list")))
                rep = shared[0] if shared else cid
                if lvl == "1" and ctype == "Data":
                    if kind == "E":
                        prof.l1d_e_kib = max(prof.l1d_e_kib, cbytes // 1024)
                    else:
                        prof.l1d_p_kib = max(prof.l1d_p_kib, cbytes // 1024)
                elif lvl == "2":
                    unique_l2[rep] = cbytes
                    if kind == "E":
                        prof.l2_e_cluster_kib = max(prof.l2_e_cluster_kib, cbytes // 1024)
                    else:
                        prof.l2_p_kib = max(prof.l2_p_kib, cbytes // 1024)
                elif lvl == "3":
                    unique_l3[rep] = cbytes

        if not p_set and not e_set and max_freq_seen > 0:
            freqs = {c.max_freq_khz for c in prof.cpus if c.max_freq_khz > 0}
            if len(freqs) >= 2:
                thresh = int(max_freq_seen * 0.88)
                for c in prof.cpus:
                    c.kind = "P" if c.max_freq_khz >= thresh else "E"

        l2_sum = sum(unique_l2.values())
        l3_sum = sum(unique_l3.values())
        prof.l3_mib = l3_sum / float(1024 * 1024)
        prof.sram_total_mib = (l2_sum + l3_sum) / float(1024 * 1024)

        prof.logical_threads = len(prof.cpus)
        prof.physical_p_cores = sum(1 for c in prof.cpus if c.is_primary_smt and c.kind == "P")
        prof.physical_e_cores = sum(1 for c in prof.cpus if c.is_primary_smt and c.kind == "E")
        prof.is_hybrid = prof.physical_p_cores > 0 and prof.physical_e_cores > 0
        prof.reserved_cpus = compute_reserved_cpus(prof, coexist=coexist)

        meminfo_p = p("/proc/meminfo")
        if os.path.isfile(meminfo_p):
            vals: Dict[str, int] = {}
            try:
                with open(meminfo_p, "r", encoding="utf-8", errors="replace") as f:
                    for ln in f:
                        parts = ln.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            vals[parts[0].rstrip(":")] = int(parts[1])
                prof.ram_total_gib = vals.get("MemTotal", 0) / (1024.0 * 1024.0)
                prof.ram_avail_gib = vals.get("MemAvailable", vals.get("MemFree", 0)) / (1024.0 * 1024.0)
                st_kb = vals.get("SwapTotal", 0)
                sf_kb = vals.get("SwapFree", 0)
                prof.swap_total_mib = st_kb / 1024.0
                prof.swap_used_mib = max(0.0, (st_kb - sf_kb) / 1024.0)
                prof.anon_hugepages_mib = vals.get("AnonHugePages", 0) / 1024.0
                prof.hugepages_total = vals.get("HugePages_Total", 0)
            except OSError:
                pass

        thp_raw = read_first_line(p("/sys/kernel/mm/transparent_hugepage/enabled"))
        thp_m = re.search(r"\[([^\]]+)\]", thp_raw)
        prof.thp_mode = thp_m.group(1) if thp_m else (thp_raw or "unknown")

        prof.governor = read_first_line(p("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")) or "unknown"
        pl1_s = read_first_line(p("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw"))
        pl2_s = read_first_line(p("/sys/class/powercap/intel-rapl:0/constraint_1_power_limit_uw"))
        if pl1_s.isdigit():
            prof.rapl_pl1_w = int(pl1_s) / 1e6
        if pl2_s.isdigit():
            prof.rapl_pl2_w = int(pl2_s) / 1e6
        thr_s = read_first_line(p("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count"))
        if thr_s.isdigit():
            prof.throttle_count = int(thr_s)
        prof.pkg_temp_c, prof.max_core_temp_c = read_linux_package_temp_c(linux_root)

        par_s = read_first_line(p("/proc/sys/kernel/perf_event_paranoid"))
        try:
            prof.perf_paranoid = int(par_s)
        except ValueError:
            prof.perf_paranoid = None

        for pmu_dev in ("cpu_core", "cpu"):
            rdpmc_s = read_first_line(p(f"/sys/bus/event_source/devices/{pmu_dev}/rdpmc"))
            if rdpmc_s.isdigit():
                prof.rdpmc_mode = int(rdpmc_s)
                t_s = read_first_line(p(f"/sys/bus/event_source/devices/{pmu_dev}/type"))
                if t_s.isdigit():
                    prof.pmu_core_type = int(t_s)
                break

        umw_s = read_first_line(p("/sys/devices/system/cpu/umwait_control/max_time"))
        if umw_s.isdigit():
            prof.umwait_max_time = int(umw_s)

        _probe_linux_dram_readonly(prof, linux_root)
        _probe_linux_msr_readonly(prof, prof.primary_p_cpus(exclude_reserved=True), linux_root)
        _probe_linux_gpu_and_irqs(prof, linux_root)

        proc_dir = p("/proc")
        if os.path.isdir(proc_dir) and not linux_root:
            for pid_s in os.listdir(proc_dir):
                if not pid_s.isdigit():
                    continue
                comm = read_first_line(os.path.join(proc_dir, pid_s, "comm"))
                if any(g in comm for g in ("llama-server", "vllm", "ollama", "sglang")):
                    prof.gpu_server_detected = True
                    prof.gpu_process_desc = f"{comm} (PID {pid_s})"
                    break

    elif prof.os_name == "darwin":
        brand = _MAC_BRIDGE.sysctl_str("machdep.cpu.brand_string")
        hw_model = _MAC_BRIDGE.sysctl_str("hw.model")
        prof.cpu_model = brand or hw_model or "Apple CPU"

        logical = max(1, _MAC_BRIDGE.sysctl_int("hw.logicalcpu", os.cpu_count() or 1))
        phys = max(1, _MAC_BRIDGE.sysctl_int("hw.physicalcpu", logical))
        p_phys = _MAC_BRIDGE.sysctl_int("hw.perflevel0.physicalcpu", 0)
        e_phys = _MAC_BRIDGE.sysctl_int("hw.perflevel1.physicalcpu", 0)

        if p_phys > 0 and e_phys > 0:
            prof.is_hybrid = True
            prof.physical_p_cores = p_phys
            prof.physical_e_cores = e_phys
            cid = 0
            for _ in range(p_phys):
                prof.cpus.append(LogicalCpuInfo(cid, cid, "P", True))
                cid += 1
            for _ in range(e_phys):
                prof.cpus.append(LogicalCpuInfo(cid, cid, "E", True))
                cid += 1
        else:
            prof.is_hybrid = False
            prof.physical_p_cores = phys
            prof.physical_e_cores = 0
            for i in range(logical):
                prof.cpus.append(LogicalCpuInfo(i, i % phys, "P", i < phys))
        prof.logical_threads = len(prof.cpus)

        if "arm" in prof.arch or "aarch64" in prof.arch:
            prof.isa.add("neon")
            prof.dram_type = "Unified LPDDR5/LPDDR4X"
            prof.dram_source = "apple-silicon-uma"
        else:
            feats = " ".join([
                _MAC_BRIDGE.sysctl_str("machdep.cpu.features"),
                _MAC_BRIDGE.sysctl_str("machdep.cpu.extfeatures"),
                _MAC_BRIDGE.sysctl_str("machdep.cpu.leaf7_features"),
            ]).upper().split()
            fset = set(feats)
            mac_map = {
                "SSE4.2": "sse4.2", "AVX1.0": "avx", "AVX2": "avx2",
                "FMA": "fma", "F16C": "f16c", "BMI1": "bmi1", "BMI2": "bmi2",
                "GFNI": "gfni", "AVXVNNI": "avx_vnni", "AVX_VNNI": "avx_vnni",
                "WAITPKG": "waitpkg", "AVX512F": "avx512f",
            }
            for k_tok, norm_f in mac_map.items():
                if k_tok in fset:
                    prof.isa.add(norm_f)
            if hw_model.startswith("iMac20,"):
                prof.dram_type = "DDR4"
                prof.dram_speed_mts = 2667
                prof.dram_channels_hint = "Dual-Channel SO-DIMM"
                prof.dram_source = f"mac-model ({hw_model})"
            else:
                prof.dram_type = "DDR4"
                prof.dram_source = "intel-mac"

        l1d = _MAC_BRIDGE.sysctl_int("hw.l1dcachesize", 0)
        l2 = _MAC_BRIDGE.sysctl_int("hw.l2cachesize", 0)
        l3 = _MAC_BRIDGE.sysctl_int("hw.l3cachesize", 0)
        prof.l1d_p_kib = l1d // 1024
        prof.l2_p_kib = l2 // 1024
        prof.l3_mib = l3 / float(1024 * 1024) if l3 > 0 else 0.0
        l2_inst = 1 if prof.is_hybrid else max(1, prof.physical_p_cores)
        prof.sram_total_mib = (l2 * l2_inst + max(0, l3)) / float(1024 * 1024)

        prof.ram_total_gib, prof.ram_avail_gib, prof.swap_used_mib = _MAC_BRIDGE.read_mem_swap()
        prof.pkg_temp_c = _MAC_BRIDGE.read_cpu_temp_c()
        prof.max_core_temp_c = prof.pkg_temp_c
        prof.governor = "macos-managed"
        prof.thp_mode = "superpage-2m"
        prof.lockdown_mode = "macos-xnu"
        prof.msr_note = "N/A on macOS XNU (KETTLE_USE_NTA=0 default active)"
        prof.reserved_cpus = compute_reserved_cpus(prof, coexist=coexist)

    return prof


# ---------------------------------------------------------------------------
# Subcommand 1: `kettle doctor`
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class DoctorCheck:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL" | "INFO"
    summary: str
    fix: str = ""


def evaluate_doctor_checks(prof: SystemProfile, thermal_limit_c: float = 78.0) -> List[DoctorCheck]:
    checks: List[DoctorCheck] = []
    p_non_res = prof.primary_p_cpus(exclude_reserved=True)
    default_decode = p_non_res[: min(4, len(p_non_res))] or [0]
    decode_sibs = prof.physical_core_siblings(default_decode)

    # 1. CPU Model & Topology (P/E Hybrid Detection)
    topo_kind = "Hybrid P+E" if prof.is_hybrid else "Homogeneous"
    topo_str = (
        f"{prof.cpu_model} | {prof.physical_p_cores}P"
        + (f"+{prof.physical_e_cores}E" if prof.physical_e_cores > 0 else "")
        + f" ({prof.logical_threads}T, {topo_kind}, SRAM {prof.sram_total_mib:.1f} MiB)"
    )
    res_str = format_cpu_list(prof.reserved_cpus) or "none"
    dec_str = f"-t {len(default_decode)} -C {format_cpu_mask_hex(default_decode)} [{format_cpu_list(default_decode)}]"
    if prof.physical_p_cores >= 4:
        checks.append(DoctorCheck("CPU & P/E Topology", "PASS", f"{topo_str} | Decode {dec_str}, Reserved [{res_str}]"))
    else:
        checks.append(DoctorCheck(
            "CPU & P/E Topology", "WARN",
            f"{topo_str} (<4 physical P-cores; coexistence headroom tight)",
            "Use --no-coexist when running CPU-only without a live GPU server.",
        ))

    # 2. Vector & Coexistence ISA Flags
    tier = prof.kernel_tier()
    wanted_flags = ("avx2", "fma", "f16c", "gfni", "avx_vnni", "waitpkg")
    flag_badges = " ".join(
        f"{fl.upper()}={'Y' if fl in prof.isa else 'n'}" for fl in wanted_flags
    )
    if tier == "gfni-vnni":
        checks.append(DoctorCheck(
            "ISA & Kernel Tier", "PASS",
            f"tier={tier} ({flag_badges}) -> R8K4 KQ3S_64 & KLAT_E8_128 full speed",
        ))
    elif tier in ("avx2-fma", "avx-vnni", "neon"):
        note = "WAITPKG absent -> _mm_pause fallback" if "waitpkg" not in prof.isa and prof.arch == "x86_64" else "native SIMD active"
        checks.append(DoctorCheck(
            "ISA & Kernel Tier", "PASS",
            f"tier={tier} ({flag_badges}) -> {note}",
        ))
    else:
        checks.append(DoctorCheck(
            "ISA & Kernel Tier", "FAIL",
            f"tier={tier} ({flag_badges}) -> AVX2+FMA missing!",
            "If running inside a VM (QEMU/KVM/Proxmox), set CPU type to '-cpu host'.",
        ))

    # 3. DRAM Generation & Controller Info
    mts_s = f"-{prof.dram_speed_mts}" if prof.dram_speed_mts > 0 else ""
    ch_s = f" | {prof.dram_channels_hint}" if prof.dram_channels_hint else ""
    dram_status = "PASS" if prof.dram_type != "Unknown" else "INFO"
    checks.append(DoctorCheck(
        "DRAM Subsystem", dram_status,
        f"{prof.dram_type}{mts_s}{ch_s} [{prof.dram_source}]",
    ))

    # 4. Read-only MSR 0x1A4 & Kernel Lockdown Status
    if prof.os_name != "linux":
        checks.append(DoctorCheck("MSR 0x1A4 & Lockdown", "INFO", prof.msr_note))
    else:
        if prof.msr_readable and prof.msr_1a4_values:
            all_23 = all((v & 0x23) == 0x23 for v in prof.msr_1a4_values.values())
            tag = "L2 Streamer+Spatial+AMP hardware-capped (0x23)" if all_23 else "Stock HW prefetchers active (keep KETTLE_USE_NTA=0)"
            checks.append(DoctorCheck(
                "MSR 0x1A4 & Lockdown", "PASS",
                f"lockdown=[{prof.lockdown_mode}] | {prof.msr_note} -> {tag}",
            ))
        elif prof.lockdown_mode in ("integrity", "confidentiality"):
            checks.append(DoctorCheck(
                "MSR 0x1A4 & Lockdown", "PASS",
                f"lockdown=[{prof.lockdown_mode}] (Secure Boot blocks MSR writes; zero-root KETTLE_USE_NTA=0 + SQ_PACER=1 ready)",
            ))
        else:
            checks.append(DoctorCheck(
                "MSR 0x1A4 & Lockdown", "INFO",
                f"lockdown=[{prof.lockdown_mode}] | {prof.msr_note} (zero-root KETTLE_USE_NTA=0 default safe)",
            ))

    # 5. perf_event_paranoid & Userspace rdpmc
    if prof.os_name != "linux":
        checks.append(DoctorCheck("PMU & Zero-Root rdpmc", "INFO", "Linux perf_event/rdpmc N/A on macOS (TSC rate pacer used)"))
    else:
        par = prof.perf_paranoid
        rdp = prof.rdpmc_mode
        umw = f", umwait_max={prof.umwait_max_time}" if prof.umwait_max_time is not None else ""
        if par is not None and par <= 2 and rdp in (1, 2):
            checks.append(DoctorCheck(
                "PMU & Zero-Root rdpmc", "PASS",
                f"perf_event_paranoid={par} (<=2), rdpmc={rdp} (pmu_type={prof.pmu_core_type}{umw}) -> KETTLE_SQ_RDPMC_PI (~7ns)",
            ))
        elif par is not None and par > 2:
            checks.append(DoctorCheck(
                "PMU & Zero-Root rdpmc", "WARN",
                f"perf_event_paranoid={par} (>2 blocks unprivileged SQ PMU; using TSC fallback)",
                "sudo sysctl -w kernel.perf_event_paranoid=2",
            ))
        else:
            checks.append(DoctorCheck(
                "PMU & Zero-Root rdpmc", "WARN",
                f"perf_event_paranoid={par}, rdpmc={rdp} (userspace rdpmc off; using TSC fallback)",
                "echo 1 | sudo tee /sys/bus/event_source/devices/cpu*/rdpmc",
            ))

    # 6. GPU PCIe IRQ Affinity & SHM Quiet Gate
    gate_s = (
        f"SHM gate ACTIVE (epochs={prof.shm_gate.producer_epochs}, paused={prof.shm_gate.paused_ms:.1f}ms)"
        if (prof.shm_gate.present and prof.shm_gate.valid_magic)
        else "SHM gate idle"
    )
    if prof.os_name != "linux":
        checks.append(DoctorCheck("GPU & PCIe IRQ Affinity", "INFO", "macOS IOKit managed IRQ routing"))
    elif not prof.gpu_irqs:
        g_desc = ", ".join(prof.gpu_names) if prof.gpu_names else "no discrete PCIe GPU IRQ active"
        checks.append(DoctorCheck("GPU & PCIe IRQ Affinity", "PASS", f"{g_desc} | {gate_s}"))
    else:
        collisions: List[GpuIrqInfo] = []
        irq_summaries: List[str] = []
        for gi in prof.gpu_irqs:
            aff_s = format_cpu_list(gi.affinity_cpus) or "?"
            irq_summaries.append(f"IRQ {gi.irq} ({gi.driver})->CPU [{aff_s}]")
            if set(gi.affinity_cpus) & decode_sibs:
                collisions.append(gi)
        target_irq_cpu = prof.reserved_cpus[0] if prof.reserved_cpus else max(0, prof.logical_threads - 1)
        if collisions:
            c0 = collisions[0]
            checks.append(DoctorCheck(
                "GPU & PCIe IRQ Affinity", "WARN",
                f"COLLISION: {'; '.join(irq_summaries)} overlaps decode P-cores [{format_cpu_list(sorted(decode_sibs))}]!",
                f"echo {target_irq_cpu} | sudo tee /proc/irq/{c0.irq}/smp_affinity_list",
            ))
        else:
            checks.append(DoctorCheck(
                "GPU & PCIe IRQ Affinity", "PASS",
                f"{'; '.join(irq_summaries)} isolated from decode cores | {gate_s}",
            ))

    # 7. THP / Hugepages (MADV_HUGEPAGE)
    if prof.thp_mode in ("always", "madvise", "superpage-2m"):
        hp_extra = f", AnonHugePages={prof.anon_hugepages_mib:.0f} MiB" if prof.anon_hugepages_mib > 0 else ""
        checks.append(DoctorCheck(
            "THP / Hugepages", "PASS",
            f"thp=[{prof.thp_mode}]{hp_extra} (2M MADV_HUGEPAGE weight arenas active)",
        ))
    else:
        checks.append(DoctorCheck(
            "THP / Hugepages", "WARN",
            f"thp=[{prof.thp_mode}] (4K pages cause ~3-4% page-walk TLB loss on cold MoE rings)",
            "echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled",
        ))

    # 8. Memory Headroom & Zero-Swap Invariant
    max_rss = compute_safe_max_rss_gib(prof.ram_avail_gib, bool(prof.gpu_names or prof.gpu_server_detected))
    mem_s = (
        f"MemAvail={prof.ram_avail_gib:.2f}/{prof.ram_total_gib:.2f} GiB "
        f"(safe max_rss={max_rss:.1f} GiB) | SwapUsed={prof.swap_used_mib:.1f} MiB"
    )
    if prof.os_name == "linux" and prof.swap_used_mib != 0:
        checks.append(DoctorCheck(
            "RAM & Zero-Swap Guard", "FAIL", mem_s,
            "Defer new work until the host is free of swap usage.",
        ))
    elif prof.ram_avail_gib < 2.5:
        checks.append(DoctorCheck(
            "RAM & Zero-Swap Guard", "FAIL",
            f"{mem_s} (<2.5 GiB available; sidecar will page/swap!)",
            "Free host RAM or reduce GPU --ctx-size before starting kettle-serve.",
        ))
    elif prof.ram_avail_gib < 5.5 or prof.swap_used_mib > 1024.0:
        checks.append(DoctorCheck(
            "RAM & Zero-Swap Guard", "WARN",
            f"{mem_s} (tight headroom or elevated swap; keep the sidecar GGUF inside max_rss)",
            "Ensure sidecar GGUF + 1.5 GiB KV fits strictly under max_rss_gib.",
        ))
    else:
        checks.append(DoctorCheck("RAM & Zero-Swap Guard", "PASS", mem_s))

    # 9. Thermal Sensors & Cooling Guard (<= 78C / 80C)
    thermal_limit_c = min(80.0, thermal_limit_c)
    rapl_s = f" | PL1/PL2={prof.rapl_pl1_w:.0f}/{prof.rapl_pl2_w:.0f}W" if prof.rapl_pl1_w > 0 else ""
    thr_s = f" | throttles={prof.throttle_count}" if prof.throttle_count > 0 else ""
    if not prof.pkg_temp_c > 0.0:
        if prof.os_name == "linux":
            checks.append(DoctorCheck(
                "Thermal Guard", "FAIL",
                f"No CPU package temp sensor exposed (gov={prof.governor}{rapl_s}); fail-closed on Linux",
                "On Linux bare-metal Intel, load sensor driver: sudo modprobe coretemp",
            ))
        else:
            checks.append(DoctorCheck(
                "Thermal Guard", "WARN",
                f"No CPU package temp sensor exposed (gov={prof.governor}{rapl_s})",
                "Thermal abort cannot be proven on this host.",
            ))
    elif prof.pkg_temp_c < thermal_limit_c and prof.throttle_count == 0:
        checks.append(DoctorCheck(
            "Thermal Guard", "PASS",
            f"pkg={prof.pkg_temp_c:.1f}C < {thermal_limit_c:.0f}C limit (max_core={prof.max_core_temp_c:.1f}C, gov={prof.governor}{rapl_s})",
        ))
    elif prof.pkg_temp_c < thermal_limit_c:
        checks.append(DoctorCheck("Thermal Guard", "WARN", f"Historical throttles {prof.throttle_count}"))
    else:
        checks.append(DoctorCheck(
            "Thermal Guard", "FAIL",
            f"THERMAL LIMIT: pkg={prof.pkg_temp_c:.1f}C >= {thermal_limit_c:.0f}C{thr_s}",
            "Defer new work until the host cools.",
        ))

    # 10. Recognize explicit GPU offload on llama-server without guessing from a port.
    if prof.os_name == "linux" and prof.gpu_server_detected:
        states = []
        try:
            for ent in os.listdir("/proc"):
                if not ent.isdigit():
                    continue
                try:
                    with open(f"/proc/{ent}/cmdline", "rb") as fd:
                        argv = fd.read().decode("utf-8", "replace").split("\0")
                except OSError:
                    continue
                if os.path.basename(argv[0]) != "llama-server":
                    continue
                layers = None
                for i, token in enumerate(argv):
                    key, _, inline = token.partition("=")
                    if key in ("-ngl", "--gpu-layers", "--n-gpu-layers"):
                        layers = inline or (argv[i + 1] if i + 1 < len(argv) else None)
                if layers == "all" or (layers and layers.isdecimal() and int(layers) > 0):
                    states.append("--backend-sampling" in argv or "-bs" in argv)
        except OSError:
            pass
        if states:
            checks.append(DoctorCheck(
                "GPU Backend Sampling", "PASS" if all(states) else "WARN",
                f"Explicit GPU servers with backend sampling enabled: {sum(states)}/{len(states)}",
            ))
        else:
            checks.append(DoctorCheck(
                "GPU Backend Sampling", "INFO", "No explicit GPU offload flag was visible.",
            ))

    # 11. Kettle cgroup memory / zero-swap limits
    if prof.os_name == "linux":
        cg = read_kettle_cgroup_limits()
        if not cg:
            checks.append(DoctorCheck(
                "Kettle Cgroup Limits", "WARN",
                "usualkettle.service cgroup not visible (MemoryMax / MemorySwapMax unread)",
                "Confirm the unit sets MemorySwapMax=0 and a MemoryMax below host RAM.",
            ))
        else:
            swap_max = cg.get("memory.swap.max", "")
            mem_max = cg.get("memory.max", "")
            summary = f"path={cg.get('cgroup_path')} memory.max={mem_max or '?'} memory.swap.max={swap_max or '?'}"
            if swap_max != "0" or cg.get("memory.swap.current") != "0":
                checks.append(DoctorCheck(
                    "Kettle Cgroup Limits", "FAIL",
                    f"{summary} (swap must be 0 to stop Glimmer/Kettle paging)",
                    "Set MemorySwapMax=0 on usualkettle.service. Do not edit the unit without operator approval.",
                ))
            elif mem_max in ("", "max"):
                checks.append(DoctorCheck(
                    "Kettle Cgroup Limits", "WARN",
                    f"{summary} (unbounded MemoryMax can OOM the host)",
                    "Cap MemoryMax below resident Glimmer + Kettle working sets.",
                ))
            else:
                checks.append(DoctorCheck("Kettle Cgroup Limits", "PASS", summary))

    return checks


def cmd_doctor(args: argparse.Namespace) -> int:
    if not 0 < args.max_temp_c <= 80:
        sys.stderr.write("Choose a positive thermal limit at most 80 C.\n")
        return 2
    prof = probe_system(coexist=not args.no_coexist, shm_path=args.shm_path)
    checks = evaluate_doctor_checks(prof, thermal_limit_c=args.max_temp_c)

    if args.json:
        payload = {
            "version": VERSION,
            "hostname": prof.hostname,
            "os": prof.os_name,
            "arch": prof.arch,
            "cpu_model": prof.cpu_model,
            "is_hybrid": prof.is_hybrid,
            "physical_p_cores": prof.physical_p_cores,
            "physical_e_cores": prof.physical_e_cores,
            "kernel_tier": prof.kernel_tier(),
            "checks": [dataclasses.asdict(c) for c in checks],
        }
        print(json.dumps(payload, indent=2))
        return 1 if any(c.status == "FAIL" for c in checks) else 0

    st = make_style(no_color=args.no_color)
    print(st.bold(f"=== UsualKettle TrueLine v3 Doctor ({VERSION}) ==="))
    print(f"Host: {st.cyan(prof.hostname)} ({prof.os_name}/{prof.arch})  |  Thermal Envelope: < {args.max_temp_c:.0f}C (80C max)\n")

    n_pass = sum(1 for c in checks if c.status == "PASS")
    n_warn = sum(1 for c in checks if c.status == "WARN")
    n_fail = sum(1 for c in checks if c.status == "FAIL")
    n_info = sum(1 for c in checks if c.status == "INFO")

    for c in checks:
        print(f"  {st.badge(c.status)} {st.bold(f'{c.name:<23s}')} {c.summary}")

    fixes = [(c.name, c.fix) for c in checks if c.fix and c.status in ("WARN", "FAIL")]
    if fixes:
        print(f"\n{st.bold('Suggested Fixes / Optional Tuning:')}")
        for name, fix_cmd in fixes:
            print(f"  - {st.yellow(name)}: {fix_cmd}")

    verdict = (
        st.bold_red("BLOCKED — resolve [FAIL] items before tuning")
        if n_fail > 0
        else st.bold_green("READY — run 'kettle tune' next")
    )
    print(
        f"\nScorecard: {st.bold_green(f'{n_pass} PASS')} | "
        f"{st.bold_yellow(f'{n_warn} WARN')} | "
        f"{st.bold_red(f'{n_fail} FAIL')} | "
        f"{n_info} INFO  -->  {verdict}"
    )
    return 1 if n_fail > 0 else 0


# ---------------------------------------------------------------------------
# Subcommand 2: `kettle tune` (Safe Temp-Guarded Sweep + profile.toml Emitter)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class SweepPoint:
    label: str
    cpus: List[int]
    read_gbps: float
    copy_gbps: float
    temp_c: float


@dataclasses.dataclass
class TuneResult:
    points: List[SweepPoint] = dataclasses.field(default_factory=list)
    peak_read_gbps: float = 0.0
    peak_copy_gbps: float = 0.0
    peak_temp_c: float = -1.0
    thermal_aborted: bool = False
    thermal_abort_reason: str = ""
    bench_source: str = "stdlib-ctypes-memcmp"
    exotic_kq3s_gbps: float = 0.0
    exotic_klat_e8_gbps: float = 0.0
    decode_cpus: List[int] = dataclasses.field(default_factory=list)
    prefill_cpus: List[int] = dataclasses.field(default_factory=list)
    coexist_probed: bool = False
    solo_gpu_tps: float = 0.0
    conc_gpu_tps: float = 0.0
    gpu_dip_pct: float = 0.0
    use_nta: int = 0
    sq_pacer: int = 0
    sq_max_overhead_pct: int = 8
    sq_bdp_lines: float = 47.4
    rec_fast_quant: str = "KQ3S_64"
    rec_primary_quant: str = "KQ3S_64"
    rec_balanced_quant: str = "KQ3S_64"
    rec_protect_quant: str = "Q6_K_8x8"


def _load_c_mem_funcs() -> Tuple[Any, Any]:
    """Loads C memcmp & memcpy via ctypes.CDLL (releases Python GIL during call!)."""
    candidates = (
        ["/usr/lib/libSystem.B.dylib"]
        if platform.system().lower() == "darwin"
        else ["libc.so.6", None]
    )
    for soname in candidates:
        try:
            lib = ctypes.CDLL(soname)
            memcmp_fn = lib.memcmp
            memcmp_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            memcmp_fn.restype = ctypes.c_int
            memcpy_fn = lib.memcpy
            memcpy_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            memcpy_fn.restype = ctypes.c_void_p
            return memcmp_fn, memcpy_fn
        except Exception:
            continue
    return None, None


def _pin_calling_thread_linux(cpu_id: int) -> None:
    if cpu_id < 0 or not hasattr(os, "sched_setaffinity"):
        return
    try:
        os.sched_setaffinity(0, {cpu_id})
    except OSError:
        pass


def run_stdlib_bandwidth_point(
    label: str,
    cpus: List[int],
    total_arena_mib: int = 128,
    iters: int = 4,
    reps: int = 2,
) -> Tuple[float, float]:
    """GIL-releasing multi-thread cold-DRAM pure-read (memcmp) & copy (memcpy) sweep point.

    Keeps total working set >= total_arena_mib (>= 3x L3 SRAM) across all thread counts
    so 1P/2P never artificially fit inside L3 cache.
    """
    memcmp_fn, memcpy_fn = _load_c_mem_funcs()
    n_threads = max(1, len(cpus))
    sz = max(4 * 1024 * 1024, ((max(64, total_arena_mib) * 1024 * 1024) // 2) // n_threads)

    if memcmp_fn is None or memcpy_fn is None:
        ba = bytearray(b"\x5a" * sz)
        bb = bytearray(b"\x5a" * sz)
        t0 = time.perf_counter()
        _ = (ba == bb)
        dt = max(1e-6, time.perf_counter() - t0)
        gbps = (2.0 * sz) / dt / 1e9
        return gbps, gbps * 0.85

    bufs_a = [ctypes.create_string_buffer(sz) for _ in range(n_threads)]
    bufs_b = [ctypes.create_string_buffer(sz) for _ in range(n_threads)]
    for idx in range(n_threads):
        ctypes.memset(bufs_a[idx], 0x5A + (idx & 7), sz)
        ctypes.memset(bufs_b[idx], 0x5A + (idx & 7), sz)
        bufs_b[idx][sz - 1] = bytes([(0x5A + (idx & 7)) ^ 0x01])

    best_read_gbps = 0.0
    best_copy_gbps = 0.0

    for mode in ("read", "copy"):
        for _ in range(reps):
            bar = threading.Barrier(n_threads)
            dts = [0.0] * n_threads

            def worker(tid: int, cpu_target: int, m: str) -> None:
                _pin_calling_thread_linux(cpu_target)
                pa = ctypes.addressof(bufs_a[tid])
                pb = ctypes.addressof(bufs_b[tid])
                if m == "read":
                    memcmp_fn(pa, pb, sz)
                else:
                    memcpy_fn(pa, pb, sz)
                bar.wait()
                t0 = time.perf_counter()
                if m == "read":
                    for _ in range(iters):
                        memcmp_fn(pa, pb, sz)
                else:
                    for _ in range(iters):
                        memcpy_fn(pa, pb, sz)
                dts[tid] = time.perf_counter() - t0
                if m == "copy":
                    bufs_a[tid][sz - 1] = bytes([(0x5A + (tid & 7))])

            threads = [
                threading.Thread(target=worker, args=(i, cpus[i], mode))
                for i in range(n_threads)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            dt = max(1e-6, max(dts))
            gbps = (n_threads * iters * 2.0 * sz) / dt / 1e9
            if mode == "read" and gbps > best_read_gbps:
                best_read_gbps = gbps
            elif mode == "copy" and gbps > best_copy_gbps:
                best_copy_gbps = gbps

    return best_read_gbps, best_copy_gbps


def _find_repo_binary(name: str) -> Optional[str]:
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    repo_root = os.path.dirname(script_dir)
    candidates = [
        os.path.join(repo_root, "build", name),
        os.path.join(os.getcwd(), "build", name),
        shutil.which(name) or "",
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def _try_parse_kettle_bench(bin_path: str, peak_gbps: float, thermal_abort_c: float, timeout_s: float) -> Tuple[float, float]:
    """Runs build/kettle-bench within strict timeout and extracts KQ3S_64 & KLAT_E8 GB/s."""
    kq3s_gbps = 0.0
    klat_gbps = 0.0
    try:
        proc = subprocess.run(
            [
                bin_path,
                "--peak-gbps", f"{max(10.0, peak_gbps):.2f}",
                "--thermal-abort", f"{thermal_abort_c:.1f}",
            ],
            capture_output=True,
            text=True,
            timeout=max(3.0, timeout_s),
        )
        out = proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
    except Exception:
        return 0.0, 0.0

    for ln in out.splitlines():
        if "KQ3S_64_R8K4" in ln and "B=1" in ln:
            m = re.search(r"\|\s*([0-9]+\.[0-9]+)\s*GB/s", ln)
            if m:
                kq3s_gbps = float(m.group(1))
        elif "KLAT_E8_GOSSET" in ln and "B=1" in ln:
            m = re.search(r"\|\s*([0-9]+\.[0-9]+)\s*GB/s", ln)
            if m:
                klat_gbps = float(m.group(1))
    return kq3s_gbps, klat_gbps


def _probe_gpu_sse_tps(gpu_url: str, model_id: str, duration_s: float = 3.0) -> Optional[float]:
    """Only send requests to the explicitly selected idle model."""
    from evaluation.live_guard import inspect_endpoint
    inspect_endpoint(gpu_url, model_id)
    parsed = urllib.parse.urlparse(gpu_url)
    host, port = parsed.hostname, parsed.port

    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "Explain dual-channel DDR4/DDR5 row-buffer locality in detail."}],
        "max_tokens": 512,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }).encode("utf-8")

    tok_ts: List[float] = []
    t_end = time.perf_counter() + duration_s
    try:
        conn = http.client.HTTPConnection(host, port, timeout=max(5.0, duration_s + 2.0))
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            conn.close()
            return None
        while time.perf_counter() < t_end:
            raw_ln = resp.fp.readline()
            if not raw_ln:
                break
            now = time.perf_counter()
            ln = raw_ln.decode("utf-8", errors="ignore").strip()
            if not ln.startswith("data:"):
                continue
            d_s = ln[5:].strip()
            if d_s == "[DONE]":
                break
            try:
                evt = json.loads(d_s)
                choices = evt.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        tok_ts.append(now)
            except ValueError:
                continue
        conn.close()
    except Exception:
        return None

    if len(tok_ts) < 4:
        return None
    span = tok_ts[-1] - tok_ts[1]
    if span <= 0.05:
        return None
    return (len(tok_ts) - 2) / span


def select_optimal_decode_cpus(
    p_cores: List[int],
    p_points: List[SweepPoint],
    coexist: bool = True,
) -> List[int]:
    """Finds smallest P-core subset (>= min_p compute floor) saturating DRAM bandwidth knee."""
    if not p_cores:
        return [0]
    min_p = min(4, len(p_cores))  # Sub-4-bit unpack + WHT64/GFNI compute floor
    if not p_points:
        return p_cores[:min_p]
    p_peak = max((pt.read_gbps for pt in p_points), default=0.0)
    knee_ratio = 0.92 if coexist else 0.96
    for pt in p_points:
        if len(pt.cpus) >= min_p and p_peak > 0.0 and pt.read_gbps >= p_peak * knee_ratio:
            return list(pt.cpus)
    eligible = [pt for pt in p_points if len(pt.cpus) >= min_p]
    if eligible:
        return list(max(eligible, key=lambda x: x.read_gbps).cpus)
    return p_cores[:min_p]


def run_tune_sweep(
    prof: SystemProfile,
    thermal_abort_c: float = 78.0,
    max_seconds: float = 28.0,
    quick: bool = False,
    coexist: bool = True,
    probe_coexist: Optional[bool] = None,
    gpu_url: str = "",
    use_kettle_bench: bool = True,
    gpu_model: str = "",
) -> TuneResult:
    res = TuneResult()
    t_start = time.perf_counter()

    def check_temp(stage: str) -> float:
        tc = read_current_temp_c()
        if tc > res.peak_temp_c:
            res.peak_temp_c = tc
        if prof.os_name == "linux" and not tc > 0:
            res.thermal_aborted = True
            res.thermal_abort_reason = f"Missing CPU temperature during {stage}"
        elif tc >= thermal_abort_c:
            res.thermal_aborted = True
            res.thermal_abort_reason = f"CPU package temp {tc:.1f}C >= {thermal_abort_c:.1f}C limit during {stage}"
        return tc

    check_temp("pre-flight")
    if res.thermal_aborted:
        return res

    p_cores = prof.primary_p_cpus(exclude_reserved=coexist)
    if not p_cores:
        p_cores = [0]
    all_phys = prof.all_non_reserved_physical_cpus(exclude_reserved=coexist) or p_cores

    candidate_counts: List[int] = []
    for k in (1, 2, 3, 4, 5, 6, 8, 10, 12, len(p_cores)):
        if 1 <= k <= len(p_cores) and k not in candidate_counts:
            if quick and k in (3, 5, 10, 12) and k != len(p_cores):
                continue
            candidate_counts.append(k)

    arena_mib = max(96 if quick else 128, min(256, int(prof.sram_total_mib * 3.0)))
    iters = 3 if quick else 5
    reps = 1 if quick else 2

    for k in candidate_counts:
        if (time.perf_counter() - t_start) > max_seconds * 0.65:
            break
        check_temp(f"{k}P-pre")
        if res.thermal_aborted:
            return res
        subset = p_cores[:k]
        rd_gbps, cp_gbps = run_stdlib_bandwidth_point(
            f"{k}P", subset, total_arena_mib=arena_mib, iters=iters, reps=reps
        )
        tc = check_temp(f"{k}P-post")
        res.points.append(SweepPoint(f"{k}P", subset, rd_gbps, cp_gbps, tc))
        res.peak_read_gbps = max(res.peak_read_gbps, rd_gbps)
        res.peak_copy_gbps = max(res.peak_copy_gbps, cp_gbps)
        if res.thermal_aborted:
            return res

    if len(all_phys) > len(p_cores) and (time.perf_counter() - t_start) < max_seconds * 0.72:
        check_temp("all-phys-pre")
        if not res.thermal_aborted:
            rd_gbps, cp_gbps = run_stdlib_bandwidth_point(
                f"{len(all_phys)}T-hybrid", all_phys, total_arena_mib=arena_mib, iters=max(2, iters - 1), reps=1
            )
            tc = check_temp("all-phys-post")
            res.points.append(SweepPoint(f"{len(all_phys)}T-hybrid", all_phys, rd_gbps, cp_gbps, tc))
            res.peak_read_gbps = max(res.peak_read_gbps, rd_gbps)
            res.peak_copy_gbps = max(res.peak_copy_gbps, cp_gbps)

    if "DDR4/DDR5" in prof.dram_type and res.peak_read_gbps > 0.0:
        prof.dram_type = "DDR5" if res.peak_read_gbps >= 50.0 else "DDR4"
        prof.dram_source = f"measured ({res.peak_read_gbps:.1f} GB/s)"

    p_points = [pt for pt in res.points if pt.label.endswith("P")]
    res.decode_cpus = select_optimal_decode_cpus(p_cores, p_points, coexist=coexist)
    res.prefill_cpus = all_phys

    if use_kettle_bench and not quick and not res.thermal_aborted:
        kb_bin = _find_repo_binary("kettle-bench")
        rem = max_seconds - (time.perf_counter() - t_start)
        if kb_bin and rem >= 9.0:
            kq3, klat = _try_parse_kettle_bench(kb_bin, res.peak_read_gbps, thermal_abort_c, min(14.0, rem - 2.0))
            if kq3 > 0.0 or klat > 0.0:
                res.bench_source = "stdlib-ctypes + kettle-bench"
                res.exotic_kq3s_gbps = kq3
                res.exotic_klat_e8_gbps = klat
            check_temp("kettle-bench-post")

    do_coexist_probe = probe_coexist is True and coexist
    rem = max_seconds - (time.perf_counter() - t_start)
    if do_coexist_probe and rem >= 6.5 and not res.thermal_aborted:
        win_s = min(3.0, max(1.8, (rem - 1.0) / 2.0))
        solo_tps = _probe_gpu_sse_tps(gpu_url, gpu_model, duration_s=win_s)
        if solo_tps is not None and solo_tps > 1.0:
            stop_bg = threading.Event()

            def bg_mem_load() -> None:
                while not stop_bg.is_set():
                    run_stdlib_bandwidth_point("coexist-bg", res.decode_cpus, total_arena_mib=128, iters=2, reps=1)

            bg_t = threading.Thread(target=bg_mem_load, daemon=True)
            bg_t.start()
            try:
                conc_tps = _probe_gpu_sse_tps(gpu_url, gpu_model, duration_s=win_s)
            finally:
                stop_bg.set()
                bg_t.join(timeout=2.0)
            if conc_tps is not None and conc_tps > 0.5:
                res.coexist_probed = True
                res.solo_gpu_tps = solo_tps
                res.conc_gpu_tps = conc_tps
                res.gpu_dip_pct = ((conc_tps - solo_tps) / solo_tps) * 100.0
            check_temp("coexist-probe-post")

    msr_all_23 = bool(prof.msr_1a4_values) and all((v & 0x23) == 0x23 for v in prof.msr_1a4_values.values())
    res.use_nta = 0
    has_gpu_env = coexist and (prof.os_name == "linux") and (
        bool(prof.gpu_names) or prof.gpu_server_detected or res.coexist_probed or len(prof.gpu_irqs) > 0
    )
    res.sq_pacer = 0  # Requires separate matched coexistence evidence.
    eff_bw = max(20.0, res.peak_read_gbps)
    res.sq_bdp_lines = round((eff_bw * 1e9 * 80e-9) / 64.0, 1)

    if msr_all_23:
        res.sq_max_overhead_pct = 6
    elif res.coexist_probed and res.gpu_dip_pct < -3.5:
        res.sq_max_overhead_pct = 14
    else:
        res.sq_max_overhead_pct = 8

    max_rss = compute_safe_max_rss_gib(prof.ram_avail_gib, has_gpu_env)
    primary, balanced, res.rec_fast_quant = recommended_quants(prof, max_rss)
    res.rec_primary_quant = primary
    res.rec_balanced_quant = balanced
    res.rec_protect_quant = "Q6_K_8x8"
    return res


def render_profile_toml(prof: SystemProfile, tr: TuneResult, thermal_abort_c: float) -> str:
    """Renders ~/.config/usualkettle/profile.toml (compatible with kettle-serve & kettle_router.py)."""
    has_gpu = bool(prof.gpu_names or prof.gpu_server_detected or tr.coexist_probed)
    max_rss = compute_safe_max_rss_gib(prof.ram_avail_gib, has_gpu)
    eff_gbps = max(10.0, tr.peak_read_gbps)
    est_moe_3b = (eff_gbps * 0.85) / 1.15
    est_dense_8b = (eff_gbps * 0.85) / 3.40
    est_dense_30b = (eff_gbps * 0.85) / 15.00

    dec_mask = format_cpu_mask_hex(tr.decode_cpus)
    dec_list = format_cpu_list(tr.decode_cpus)
    pre_mask = format_cpu_mask_hex(tr.prefill_cpus)
    pre_list = format_cpu_list(tr.prefill_cpus)
    res_mask = format_cpu_mask_hex(prof.reserved_cpus)
    res_arr = "[" + ", ".join(str(c) for c in prof.reserved_cpus) + "]"
    isa_arr = "[" + ", ".join(f'"{x}"' for x in sorted(prof.isa)) + "]"
    pe_ratio = 2.00 if prof.is_hybrid else 1.00
    cli_flags = f"-t {len(tr.decode_cpus)} -C {dec_mask} --cpu-strict 1 -tb {len(tr.prefill_cpus)} -Cb {pre_mask} --poll 0"

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace('"', '\\"')

    lines = [
        "# Generated by `kettle tune` (UsualKettle TrueLine v3 Zero-Config CLI)",
        "# Compatible with `kettle-serve --config`, `kettle_router.py --kettle-config`, and `kettle top`.",
        "",
        "[meta]",
        "schema_version = 3",
        'project = "UsualKettle"',
        'profile = "TrueLine-v3"',
        f'hostname = "{esc(prof.hostname)}"',
        f'bench_source = "{esc(tr.bench_source)}"',
        f"thermal_aborted = {'true' if tr.thermal_aborted else 'false'}",
        "",
        "[hardware]",
        f'os = "{esc(prof.os_name)}"',
        f'arch = "{esc(prof.arch)}"',
        f'cpu_model = "{esc(prof.cpu_model)}"',
        f"is_hybrid = {'true' if prof.is_hybrid else 'false'}",
        f"physical_p_cores = {prof.physical_p_cores}",
        f"physical_e_cores = {prof.physical_e_cores}",
        f"logical_threads = {prof.logical_threads}",
        f"isa = {isa_arr}",
        f'dram_type = "{esc(prof.dram_type)}"',
        f"l1d_per_pcore_kib = {prof.l1d_p_kib}",
        f"l1d_per_ecore_kib = {prof.l1d_e_kib}",
        f"l2_per_pcore_kib = {prof.l2_p_kib}",
        f"l2_per_ecore_cluster_kib = {prof.l2_e_cluster_kib}",
        f"l3_total_mib = {prof.l3_mib:.2f}",
        f"total_on_die_sram_mib = {prof.sram_total_mib:.2f}",
        f'governor = "{esc(prof.governor)}"',
        f'thp_mode = "{esc(prof.thp_mode)}"',
        "",
        "[trueline]",
        f"peak_dram_gbps = {tr.peak_copy_gbps:.2f}",
        f"peak_read_gbps = {tr.peak_read_gbps:.2f}",
        f"exotic_kq3s_64_gbps = {tr.exotic_kq3s_gbps:.2f}",
        f"exotic_klat_e8_128_gbps = {tr.exotic_klat_e8_gbps:.2f}",
        f"peak_observed_temp_c = {tr.peak_temp_c:.2f}",
        f"thermal_abort_c = {thermal_abort_c:.2f}",
        f"p_to_e_compute_ratio = {pe_ratio:.2f}",
        f"est_moe_3b_q3_tps = {est_moe_3b:.2f}",
        f"est_dense_8b_q3_tps = {est_dense_8b:.2f}",
        f"est_dense_30b_q4_tps = {est_dense_30b:.2f}",
        "",
        "[coexistence]",
        f"ram_total_gib = {prof.ram_total_gib:.2f}",
        f"ram_available_gib = {prof.ram_avail_gib:.2f}",
        f"swap_used_gib = {prof.swap_used_mib / 1024.0:.3f}",
        f"gpu_server_detected = {'true' if has_gpu else 'false'}",
        f'detected_gpu_process = "{esc(prof.gpu_process_desc)}"',
        f"max_rss_gib = {max_rss:.2f}",
        "forbid_swap = true",
        f"reserved_housekeeping_cpus = {res_arr}",
        f'reserved_cpu_mask = "{res_mask}"',
        f"coexist_probed = {'true' if tr.coexist_probed else 'false'}",
        f"observed_gpu_dip_pct = {tr.gpu_dip_pct:.2f}",
        "",
        "[scheduler]",
        f"decode_threads = {len(tr.decode_cpus)}",
        f'decode_cpus = "{dec_list}"',
        f'decode_cpu_mask = "{dec_mask}"',
        f"prefill_threads = {len(tr.prefill_cpus)}",
        f'prefill_cpus = "{pre_list}"',
        f'prefill_cpu_mask = "{pre_mask}"',
        f"p_to_e_tile_weight = {pe_ratio:.2f}",
        'barrier = "pause"',
        f'cli_flags = "{cli_flags}"',
        "",
        "[env]",
        f"KETTLE_USE_NTA = {tr.use_nta}",
        f"KETTLE_SQ_PACER = {tr.sq_pacer}",
        f"KETTLE_SQ_MAX_OVERHEAD_PCT = {tr.sq_max_overhead_pct}",
        f"KETTLE_SQ_BDP_LINES = {tr.sq_bdp_lines:.1f}",
        f"KETTLE_IMC_WORKERS = {len(tr.decode_cpus)}",
        "",
        "[kernels]",
        f'tier = "{prof.kernel_tier()}"',
        f"use_gfni = {'true' if 'gfni' in prof.isa else 'false'}",
        f"use_avx_vnni = {'true' if 'avx_vnni' in prof.isa else 'false'}",
        f"use_waitpkg = {'true' if 'waitpkg' in prof.isa else 'false'}",
        "repack_arena_madv_hugepage = true",
        "repack_arena_map_shared = false",
        "",
        "[quant_policy]",
        'mode = "trueline-v3-rd"',
        f'recommended_quant = "{tr.rec_primary_quant}"',
        f'recommended_fast = "{tr.rec_fast_quant}"',
        f'recommended_balanced = "{tr.rec_balanced_quant}"',
        f'protect_quant = "{tr.rec_protect_quant}"',
        'protect_tensors = ["token_embd", "output", "attn_*", "ssm_*", "ffn_gate_inp", "ffn_*_shexp"]',
        f'routed_moe_expert_target = "{tr.rec_balanced_quant}"',
        f'outer_moe_expert_target = "{tr.rec_primary_quant}"',
        "",
        "[server]",
        'host = "127.0.0.1"',
        "port = 18082",
        "openai_compat = true",
        "gpu_sidecar_port_avoid = 18081",
    ]
    return "\n".join(lines) + "\n"


def cmd_tune(args: argparse.Namespace) -> int:
    st = make_style(no_color=args.no_color)
    t0 = time.perf_counter()
    coexist = not args.no_coexist
    prof = probe_system(coexist=coexist)

    if args.out != "-":
        print(st.bold(f"=== UsualKettle TrueLine v3 Auto-Tuner ({VERSION}) ==="))
        print(
            f"CPU: {prof.cpu_model} ({prof.physical_p_cores}P+{prof.physical_e_cores}E, tier={prof.kernel_tier()}) | "
            f"Thermal Abort: {args.thermal_abort:.1f}C | Budget: <={args.max_seconds:.0f}s"
        )

    if not 0 < args.thermal_abort <= 80:
        sys.stderr.write("Choose a positive thermal limit at most 80 C.\n")
        return 2
    if prof.os_name == "linux" and prof.swap_used_mib:
        sys.stderr.write("Cannot tune with swap in use.\n")
        return 2
    if args.probe_coexist and (not args.gpu_url or not args.gpu_model or not coexist or args.skip_coexist_probe):
        sys.stderr.write("A live probe requires --gpu-url and --gpu-model without conflicting flags.\n")
        return 2
    tr = run_tune_sweep(
        prof=prof,
        thermal_abort_c=args.thermal_abort,
        max_seconds=args.max_seconds,
        quick=args.quick,
        coexist=coexist,
        probe_coexist=args.probe_coexist,
        gpu_model=args.gpu_model,
        gpu_url=args.gpu_url,
        use_kettle_bench=not args.no_kettle_bench,
    )
    elapsed = time.perf_counter() - t0

    if tr.thermal_aborted:
        sys.stderr.write(st.bold_red(f"\n[THERMAL ABORT] {tr.thermal_abort_reason}\n"))
        return 2

    toml_txt = render_profile_toml(prof, tr, args.thermal_abort)

    if args.out == "-":
        sys.stdout.write(toml_txt)
        return 0

    for pt in tr.points:
        t_s = f"  temp={pt.temp_c:.1f}C" if pt.temp_c >= 0 else ""
        print(
            f"  [{pt.label:<10s}] cpus={format_cpu_list(pt.cpus):<18s} "
            f"read={pt.read_gbps:6.2f} GB/s  copy={pt.copy_gbps:6.2f} GB/s{t_s}"
        )
    if tr.exotic_kq3s_gbps > 0 or tr.exotic_klat_e8_gbps > 0:
        print(
            f"  [kettle-bench] KQ3S_64_R8K4={tr.exotic_kq3s_gbps:.2f} GB/s | "
            f"KLAT_E8_GOSSET={tr.exotic_klat_e8_gbps:.2f} GB/s"
        )
    if tr.coexist_probed:
        print(
            f"  [coexist-live] Solo GPU={tr.solo_gpu_tps:.2f} tok/s -> "
            f"Concurrent GPU={tr.conc_gpu_tps:.2f} tok/s ({tr.gpu_dip_pct:+.2f}%)"
        )

    out_path = os.path.expanduser(args.out)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(toml_txt)

    dec_mask = format_cpu_mask_hex(tr.decode_cpus)
    print(f"\n{st.bold_green('Tuned in ' + f'{elapsed:.1f}s')} -> wrote {st.cyan(out_path)}")
    print(
        f"  Optimal Decode : {st.bold(f'-t {len(tr.decode_cpus)} -C {dec_mask}')} "
        f"(CPUs [{format_cpu_list(tr.decode_cpus)}], peak read {tr.peak_read_gbps:.2f} GB/s)"
    )
    print(
        f"  Coexist Pacer  : {st.bold(f'KETTLE_USE_NTA={tr.use_nta} KETTLE_SQ_PACER={tr.sq_pacer} KETTLE_SQ_MAX_OVERHEAD_PCT={tr.sq_max_overhead_pct}')} "
        f"(BDP={tr.sq_bdp_lines:.1f} lines)"
    )
    print(
        f"  Quant Policy   : Primary {st.bold_cyan(tr.rec_primary_quant)} (2.125 bpw) | "
        f"Balanced {st.bold_cyan(tr.rec_balanced_quant)} (3.25 bpw) | Protected {tr.rec_protect_quant}"
    )
    print(
        f"\nLaunch Sidecar (:18082):\n"
        f"  KETTLE_USE_NTA={tr.use_nta} KETTLE_SQ_PACER={tr.sq_pacer} "
        f"KETTLE_SQ_MAX_OVERHEAD_PCT={tr.sq_max_overhead_pct} \\\n"
        f"    ./build/kettle-serve --config {out_path} --model /path/to/model-{tr.rec_primary_quant}.gguf"
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: `kettle top` (Live Dual-Bus ANSI Terminal HUD, Zero Curses!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class GpuHwStat:
    present: bool = False
    name: str = ""
    util_pct: float = -1.0
    mem_used_mib: float = 0.0
    mem_total_mib: float = 0.0
    power_w: float = -1.0
    temp_c: float = -1.0


class NvidiaMonitor:
    """Zero-fork NVML ctypes poller with nvidia-smi fallback (checked once at init)."""

    def __init__(self) -> None:
        self._nvml: Any = None
        self._handle: Any = None
        self._name: str = ""
        self._smi_bin: Optional[str] = None
        if platform.system().lower() == "linux":
            for soname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
                try:
                    lib = ctypes.CDLL(soname)
                    if lib.nvmlInit_v2() == 0:
                        h = ctypes.c_void_p()
                        if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(0), ctypes.byref(h)) == 0:
                            self._nvml = lib
                            self._handle = h
                            nbuf = ctypes.create_string_buffer(96)
                            if lib.nvmlDeviceGetName(h, nbuf, ctypes.c_uint(95)) == 0:
                                self._name = nbuf.value.decode("utf-8", errors="ignore")
                            break
                except Exception:
                    continue
        if self._nvml is None:
            self._smi_bin = shutil.which("nvidia-smi")

    def poll(self) -> GpuHwStat:
        if self._nvml is not None and self._handle is not None:
            class _Util(ctypes.Structure):
                _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

            class _Mem(ctypes.Structure):
                _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

            u = _Util()
            m = _Mem()
            mw = ctypes.c_uint(0)
            tc = ctypes.c_uint(0)
            util_v = float(u.gpu) if self._nvml.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(u)) == 0 else -1.0
            mem_ok = self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(m)) == 0
            pwr_v = (mw.value / 1000.0) if self._nvml.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(mw)) == 0 else -1.0
            tmp_v = float(tc.value) if self._nvml.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(tc)) == 0 else -1.0
            return GpuHwStat(
                present=True,
                name=self._name or "NVIDIA GPU",
                util_pct=util_v,
                mem_used_mib=(m.used / (1024.0 * 1024.0)) if mem_ok else 0.0,
                mem_total_mib=(m.total / (1024.0 * 1024.0)) if mem_ok else 0.0,
                power_w=pwr_v,
                temp_c=tmp_v,
            )

        if self._smi_bin:
            try:
                out = subprocess.check_output(
                    [
                        self._smi_bin,
                        "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                ).strip()
                first = out.splitlines()[0] if out else ""
                parts = [x.strip() for x in first.split(",")]
                if len(parts) >= 6:
                    def sf(s: str) -> float:
                        try:
                            return float(s)
                        except ValueError:
                            return -1.0
                    return GpuHwStat(
                        present=True,
                        name=parts[0],
                        util_pct=sf(parts[1]),
                        mem_used_mib=max(0.0, sf(parts[2])),
                        mem_total_mib=max(0.0, sf(parts[3])),
                        power_w=sf(parts[4]),
                        temp_c=sf(parts[5]),
                    )
            except Exception:
                pass
        return GpuHwStat(present=False)


_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")


def parse_prometheus_metrics(text: str) -> Dict[str, Any]:
    """Parses llama-server & kettle-router /metrics text into key counters/gauges."""
    out: Dict[str, Any] = {
        "pred_tokens_total": None,
        "pred_tps_gauge": None,
        "requests_processing": None,
        "router_gpu_solo_tps": None,
        "router_gpu_dip_pct": None,
    }
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(ln)
        if not m:
            continue
        name, labels, val_s = m.group(1), (m.group(2) or ""), m.group(3)
        try:
            val = float(val_s)
        except ValueError:
            continue
        norm = name.replace(":", "_")
        if norm in ("llamacpp_tokens_predicted_total", "llamacpp_predicted_tokens_total"):
            out["pred_tokens_total"] = val
        elif norm in ("llamacpp_predicted_tokens_seconds", "llamacpp_tokens_predicted_seconds"):
            out["pred_tps_gauge"] = val
        elif norm in ("llamacpp_requests_processing",):
            out["requests_processing"] = int(val)
        elif norm == "kettle_router_tps_ewma" and 'bus="gpu"' in labels and 'regime="solo"' in labels:
            out["router_gpu_solo_tps"] = val
        elif norm == "kettle_governor_gpu_slowdown_pct":
            out["router_gpu_dip_pct"] = val
    return out


def parse_slots_json(text: str) -> Tuple[int, int, int, float]:
    """Parses llama-server /slots JSON -> (busy_slots, total_slots, decoded_tokens_sum, tps_sum)."""
    try:
        arr = json.loads(text)
    except ValueError:
        return 0, 0, 0, 0.0
    if not isinstance(arr, list):
        return 0, 0, 0, 0.0
    total = len(arr)
    busy = 0
    decoded_sum = 0
    tps_sum = 0.0
    for item in arr:
        if not isinstance(item, dict):
            continue
        is_proc = bool(item.get("is_processing")) or (item.get("state", 0) not in (0, "0", "idle", None))
        if is_proc:
            busy += 1
        nd = item.get("n_decoded")
        if nd is None:
            nt = item.get("next_token")
            if isinstance(nt, list) and nt and isinstance(nt[0], dict):
                nd = nt[0].get("n_decoded", 0)
            elif isinstance(nt, dict):
                nd = nt.get("n_decoded", 0)
        if isinstance(nd, (int, float)):
            decoded_sum += int(nd)
        timings = item.get("timings")
        if isinstance(timings, dict) and timings.get("predicted_per_second"):
            try:
                if is_proc:
                    tps_sum += float(timings["predicted_per_second"])
            except (TypeError, ValueError):
                pass
    return busy, total, decoded_sum, tps_sum


@dataclasses.dataclass
class EndpointTracker:
    label: str
    url: str
    online: bool = False
    model_id: str = "-"
    busy_slots: int = 0
    total_slots: int = 0
    live_tps: float = 0.0
    last_good_tps: float = 0.0
    prev_pred_total: Optional[float] = None
    prev_slot_decoded: Optional[int] = None
    prev_ts: float = 0.0
    tick_count: int = 0

    def __post_init__(self) -> None:
        p = urllib.parse.urlparse(self.url)
        self.host = p.hostname or "127.0.0.1"
        self.port = p.port or 80

    def _http_get(self, path: str, timeout: float = 0.35) -> Tuple[int, str]:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="ignore")
            return resp.status, body
        except Exception:
            return 0, ""
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def poll(self, now: float) -> None:
        self.tick_count += 1
        dt = (now - self.prev_ts) if self.prev_ts > 0.0 else 0.0

        st_m, body_m = self._http_get("/metrics")
        st_s, body_s = self._http_get("/slots")

        if st_m == 0 and st_s == 0:
            self.online = False
            self.busy_slots = 0
            self.live_tps = 0.0
            self.prev_ts = now
            return

        if 200 <= st_m < 300 or 200 <= st_s < 300:
            self.online = True
        else:
            st_h, _ = self._http_get("/health")
            self.online = (200 <= st_h < 300)
            if not self.online:
                self.busy_slots = 0
                self.live_tps = 0.0
                self.prev_ts = now
                return

        if self.model_id == "-" or (self.tick_count % 20 == 0):
            st_mod, body_mod = self._http_get("/v1/models")
            if st_mod == 200:
                try:
                    items = (json.loads(body_mod).get("data")) or []
                    if items and isinstance(items[0], dict) and items[0].get("id"):
                        raw_id = os.path.basename(str(items[0]["id"]))
                        self.model_id = raw_id[:-5] if raw_id.endswith(".gguf") else raw_id
                except ValueError:
                    pass

        prom = parse_prometheus_metrics(body_m) if st_m == 200 else {}
        busy_s, tot_s, slot_dec, slot_tps = parse_slots_json(body_s) if st_s == 200 else (0, 0, 0, 0.0)

        if tot_s > 0:
            self.busy_slots = busy_s
            self.total_slots = tot_s
        elif prom.get("requests_processing") is not None:
            self.busy_slots = int(prom["requests_processing"])
            self.total_slots = max(self.total_slots, max(1, self.busy_slots))

        tps: Optional[float] = None
        pred_tot = prom.get("pred_tokens_total")
        if pred_tot is not None:
            if self.prev_pred_total is not None and dt > 0.05:
                d_tok = pred_tot - self.prev_pred_total
                if d_tok > 0:
                    tps = d_tok / dt
            self.prev_pred_total = pred_tot

        if tps is None and st_s == 200:
            if self.prev_slot_decoded is not None and dt > 0.05 and slot_dec > self.prev_slot_decoded:
                tps = (slot_dec - self.prev_slot_decoded) / dt
            self.prev_slot_decoded = slot_dec

        if tps is None:
            if self.busy_slots > 0:
                if slot_tps > 0.0:
                    tps = slot_tps
                elif prom.get("pred_tps_gauge") is not None and float(prom["pred_tps_gauge"]) > 0.0:
                    tps = float(prom["pred_tps_gauge"])
                else:
                    tps = self.last_good_tps
            else:
                tps = 0.0

        self.live_tps = max(0.0, float(tps or 0.0))
        if self.live_tps > 0.1:
            self.last_good_tps = self.live_tps
        self.prev_ts = now


def poll_optional_router_solo_tps(router_url: str) -> Optional[float]:
    if not router_url:
        return None
    p = urllib.parse.urlparse(router_url)
    host = p.hostname or "127.0.0.1"
    port = p.port or 18080
    conn: Optional[http.client.HTTPConnection] = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=0.20)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        prom = parse_prometheus_metrics(resp.read().decode("utf-8", errors="ignore"))
        v = prom.get("router_gpu_solo_tps")
        return float(v) if (v is not None and float(v) > 1.0) else None
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def read_cpu_ticks_snapshot() -> Dict[int, Tuple[int, int]]:
    """Returns {cpu_id: (busy_ticks, total_ticks)} across Linux /proc/stat or macOS Mach."""
    if platform.system().lower() == "darwin":
        return _MAC_BRIDGE.read_per_cpu_ticks()
    out: Dict[int, Tuple[int, int]] = {}
    if not os.path.isfile("/proc/stat"):
        return out
    try:
        with open("/proc/stat", "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if not ln.startswith("cpu"):
                    continue
                parts = ln.split()
                tag = parts[0]
                if tag == "cpu" or not tag[3:].isdigit():
                    continue
                cid = int(tag[3:])
                nums = [int(x) for x in parts[1:9] if x.isdigit()]
                if len(nums) >= 4:
                    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                    total = sum(nums)
                    out[cid] = (max(0, total - idle), total)
    except OSError:
        pass
    return out


def compute_cpu_group_pct(
    prev: Dict[int, Tuple[int, int]],
    curr: Dict[int, Tuple[int, int]],
    subset: Optional[List[int]] = None,
) -> float:
    keys = subset if subset is not None else list(curr.keys())
    d_busy = 0
    d_tot = 0
    for k in keys:
        if k in prev and k in curr:
            b0, t0 = prev[k]
            b1, t1 = curr[k]
            if t1 > t0:
                d_busy += max(0, b1 - b0)
                d_tot += (t1 - t0)
    return (100.0 * d_busy / d_tot) if d_tot > 0 else 0.0


def read_live_mem_swap() -> Tuple[float, float, float, float]:
    """Returns (ram_total_gib, ram_avail_gib, swap_used_mib, anon_huge_mib)."""
    if platform.system().lower() == "darwin":
        tot, av, sw = _MAC_BRIDGE.read_mem_swap()
        return tot, av, sw, 0.0
    vals: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                parts = ln.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vals[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        return 0.0, 0.0, 0.0, 0.0
    tot = vals.get("MemTotal", 0) / (1024.0 * 1024.0)
    av = vals.get("MemAvailable", vals.get("MemFree", 0)) / (1024.0 * 1024.0)
    sw = max(0.0, (vals.get("SwapTotal", 0) - vals.get("SwapFree", 0)) / 1024.0)
    hp = vals.get("AnonHugePages", 0) / 1024.0
    return tot, av, sw, hp


def render_bar(pct: float, width: int, ascii_only: bool) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    fill_ch = "#" if ascii_only else "█"
    emp_ch = "-" if ascii_only else "░"
    return "[" + (fill_ch * filled) + (emp_ch * (width - filled)) + "]"


def render_sparkline(vals: List[float], width: int, ascii_only: bool) -> str:
    alphabet = SPARK_ASCII if ascii_only else SPARK_UNICODE
    if not vals:
        return " " * width
    tail = vals[-width:]
    peak = max(max(tail), 1.0)
    chars: List[str] = []
    for v in tail:
        idx = int(round((max(0.0, v) / peak) * (len(alphabet) - 1)))
        chars.append(alphabet[max(0, min(len(alphabet) - 1, idx))])
    s = "".join(chars)
    return s.rjust(width)


@dataclasses.dataclass
class DualBusMetrics:
    gpu_tps: float
    cpu_tps: float
    combined_tps: float
    solo_gpu_ref: float
    gpu_dip_pct: Optional[float]
    g_net_tps: float
    coexist_active: bool


def compute_dualbus_coexistence(
    gpu_tps: float,
    cpu_tps: float,
    gpu_busy: bool,
    cpu_busy: bool,
    solo_gpu_ewma: float,
    fixed_solo: bool = False,
) -> Tuple[DualBusMetrics, float]:
    """Updates solo GPU baseline (when GPU runs solo) and computes live GPU dip % & G_net."""
    gpu_active = gpu_busy or (gpu_tps > 0.5)
    cpu_active = cpu_busy or (cpu_tps > 0.2)

    if not fixed_solo and gpu_active and not cpu_active and gpu_tps > 1.0:
        if solo_gpu_ewma <= 0.0:
            solo_gpu_ewma = gpu_tps
        else:
            solo_gpu_ewma = 0.25 * gpu_tps + 0.75 * solo_gpu_ewma

    coexist_now = gpu_active and cpu_active
    dip_pct: Optional[float] = None
    g_net = cpu_tps
    if coexist_now and solo_gpu_ewma > 0.5:
        dip_pct = ((gpu_tps - solo_gpu_ewma) / solo_gpu_ewma) * 100.0
        gpu_loss = max(0.0, solo_gpu_ewma - gpu_tps)
        g_net = cpu_tps - gpu_loss

    return (
        DualBusMetrics(
            gpu_tps=gpu_tps,
            cpu_tps=cpu_tps,
            combined_tps=gpu_tps + cpu_tps,
            solo_gpu_ref=solo_gpu_ewma,
            gpu_dip_pct=dip_pct,
            g_net_tps=g_net,
            coexist_active=coexist_now,
        ),
        solo_gpu_ewma,
    )


def render_top_frame(
    st: Style,
    width: int,
    prof: SystemProfile,
    profile_cfg: Dict[str, str],
    gpu_ep: EndpointTracker,
    cpu_ep: EndpointTracker,
    db: DualBusMetrics,
    history_tps: List[float],
    cpu_tot_pct: float,
    cpu_dec_pct: float,
    cpu_res_pct: float,
    decode_cpus: List[int],
    temp_c: float,
    thermal_limit_c: float,
    mem_tot_gib: float,
    mem_av_gib: float,
    swap_mib: float,
    swap_delta_mib: float,
    gpu_hw: GpuHwStat,
    shm_curr: ShmGateSnapshot,
    epochs_per_s: float,
    pauses_per_s: float,
    paused_ms_per_s: float,
    interval_s: float,
) -> str:
    w = max(80, min(116, width))
    inner = w - 4
    if st.ascii_only:
        tl, tr, bl, br, hz, vt, ml, mr = "+", "+", "+", "+", "-", "|", "+", "+"
    else:
        tl, tr, bl, br, hz, vt, ml, mr = "┌", "┐", "└", "┘", "─", "│", "├", "┤"

    def box_row(content: str) -> str:
        return f"{vt} {pad_ansi(content, inner)} {vt}"

    def sep_row(title: str = "") -> str:
        if not title:
            return f"{ml}{hz * (w - 2)}{mr}"
        t_seg = f" {title} "
        rem = max(0, (w - 2) - len(t_seg) - 1)
        return f"{ml}{hz}{st.bold(t_seg)}{hz * rem}{mr}"

    now_str = time.strftime("%H:%M:%S")
    hdr_t = " UsualKettle TrueLine v3 HUD (kettle top) "
    hdr_r = f" {now_str} | {interval_s:.1f}s "
    top_fill = max(0, (w - 2) - len(hdr_t) - len(hdr_r) - 1)
    top_border = f"{tl}{hz}{st.bold_cyan(hdr_t)}{hz * top_fill}{st.dim(hdr_r)}{tr}"

    rows: List[str] = [top_border]

    topo_tag = f"{prof.physical_p_cores}P" + (f"+{prof.physical_e_cores}E" if prof.physical_e_cores else "")
    compact_cpu = prof.cpu_model.replace("(R)", "").replace("(TM)", "").replace("CPU ", "").strip()
    compact_cpu = re.sub(r"\s+", " ", compact_cpu)
    prefix_plain = f"Host: {prof.hostname} ({prof.os_name}/{prof.arch})  CPU: "
    cpu_max = max(16, inner - len(prefix_plain) - len(topo_tag) - 3)
    rows.append(box_row(
        f"Host: {st.cyan(prof.hostname)} ({prof.os_name}/{prof.arch})  "
        f"CPU: {compact_cpu[:cpu_max]} ({topo_tag})"
    ))

    spark_w = 10 if inner < 86 else 16
    spark = render_sparkline(history_tps, spark_w, st.ascii_only)
    if db.coexist_active:
        mode_badge = st.bold_green("[DUAL-BUS OK]") if (db.gpu_dip_pct is None or db.gpu_dip_pct >= -2.5) else st.bold_yellow("[PACED]")
    elif gpu_ep.online or cpu_ep.online:
        mode_badge = st.cyan("[STANDBY]")
    else:
        mode_badge = st.dim("[ENDPOINTS IDLE]")

    rows.append(box_row(
        f"Combined: {st.bold_green(f'{db.combined_tps:6.2f} tok/s')} {st.cyan(spark)} "
        f"G_net: {db.g_net_tps:+6.2f} t/s  {mode_badge}"
    ))

    rows.append(sep_row("DUAL-BUS INFERENCE (GPU  +  CPU SIDECAR)"))
    mod_w = max(11, inner - 65)
    rows.append(box_row(st.dim(
        f"{'BUS':<3s} {'ENDPOINT':<18s} {'STATE':<7s} {'SLOTS':<5s} {'TOK/S':>8s}  {'COEXIST / DIP':<17s} {'MODEL':<{mod_w}s}"
    )))

    def fmt_ep(bus: str, ep: EndpointTracker, is_gpu: bool) -> str:
        addr = f"{ep.host}:{ep.port}"
        st_txt = st.bold_green("ONLINE ") if ep.online else st.dim("OFFLINE")
        sl_txt = f"{ep.busy_slots}/{ep.total_slots}" if ep.total_slots > 0 else ("0/?" if ep.online else "-/-")
        tps_s = st.bold(f"{ep.live_tps:8.2f}") if ep.live_tps > 0.05 else f"{0.0:8.2f}"
        if is_gpu:
            if db.gpu_dip_pct is not None:
                dip_raw = f"{db.gpu_dip_pct:+5.2f}% vs {db.solo_gpu_ref:.1f}"
                if db.gpu_dip_pct >= -2.0:
                    dip_txt = st.green(f"{dip_raw:<17s}")
                elif db.gpu_dip_pct >= -5.0:
                    dip_txt = st.yellow(f"{dip_raw:<17s}")
                else:
                    dip_txt = st.red(f"{dip_raw:<17s}")
            elif db.solo_gpu_ref > 0.0:
                dip_txt = f"{('solo ' + f'{db.solo_gpu_ref:.1f} t/s'):<17s}"
            else:
                dip_txt = f"{'await solo ref':<17s}"
        else:
            q_rec = profile_cfg.get("quant_policy.recommended_quant", "KQ3S_64")
            dip_txt = f"{('rec ' + q_rec):<17s}"
        return f"{bus:<3s} {addr:<18s} {st_txt} {sl_txt:<5s} {tps_s}  {dip_txt} {ep.model_id[:mod_w]}"

    rows.append(box_row(fmt_ep("GPU", gpu_ep, True)))
    rows.append(box_row(fmt_ep("CPU", cpu_ep, False)))

    rows.append(sep_row("SILICON, THERMALS & ZERO-SWAP GUARD"))
    if temp_c < 0.0:
        t_str = st.dim("N/A")
    elif temp_c <= thermal_limit_c - 6.0:
        t_str = st.green(f"{temp_c:5.1f}C / {thermal_limit_c:.0f}C [OK]")
    elif temp_c <= thermal_limit_c:
        t_str = st.yellow(f"{temp_c:5.1f}C / {thermal_limit_c:.0f}C [WARM]")
    else:
        t_str = st.bold_red(f"{temp_c:5.1f}C / {thermal_limit_c:.0f}C [HOT!]")

    sw_col = st.green if swap_delta_mib <= 8.0 else (st.yellow if swap_delta_mib <= 64.0 else st.bold_red)
    sw_str = sw_col(f"{swap_mib:5.1f} MiB (d {swap_delta_mib:+4.1f} MiB)")

    dec_lbl = f"Decode {len(decode_cpus)}P"
    rows.append(box_row(
        f"CPU Total  {render_bar(cpu_tot_pct, 16, st.ascii_only)} {cpu_tot_pct:5.1f}%  | Pkg Temp : {t_str}"
    ))
    rows.append(box_row(
        f"{dec_lbl:<10s} {render_bar(cpu_dec_pct, 16, st.ascii_only)} {cpu_dec_pct:5.1f}%  | RAM Avail: {mem_av_gib:5.2f} / {mem_tot_gib:5.2f} GiB"
    ))
    rows.append(box_row(
        f"Reserved   {render_bar(cpu_res_pct, 16, st.ascii_only)} {cpu_res_pct:5.1f}%  | Swap Used: {sw_str}"
    ))

    if gpu_hw.present:
        g_util = max(0.0, gpu_hw.util_pct)
        pwr_s = f"{gpu_hw.power_w:4.0f}W" if gpu_hw.power_w >= 0 else "?W"
        gt_s = f"{gpu_hw.temp_c:3.0f}C" if gpu_hw.temp_c >= 0 else "?C"
        rows.append(box_row(
            f"NVIDIA GPU {render_bar(g_util, 16, st.ascii_only)} {g_util:5.1f}%  | "
            f"VRAM/Pwr : {gpu_hw.mem_used_mib:5.0f}/{gpu_hw.mem_total_mib:5.0f} MiB {pwr_s} {gt_s}"
        ))
    else:
        rows.append(box_row(
            f"dGPU Stat  {st.dim('[no nvidia-smi / NVML on host]')}   | THP Mode : {prof.thp_mode}"
        ))

    rows.append(sep_row("SHM GPU QUIET GATE (/dev/shm/kettle_gpu_gate_v1) & SQ PACER"))
    if shm_curr.present and shm_curr.valid_magic:
        ghz = shm_curr.tsc_hz / 1e9
        duty_pct = min(100.0, max(0.0, paused_ms_per_s / 10.0))
        rows.append(box_row(
            f"SHM Gate : {st.bold_green('ACTIVE')} (TSC {ghz:.2f} GHz)  | "
            f"Epochs: {shm_curr.producer_epochs:10,d} ({epochs_per_s:+6.0f}/s)"
        ))
        rows.append(box_row(
            f"UMONITOR : {'C0.1 WAITPKG' if 'waitpkg' in prof.isa else 'PAUSE SPIN  '}         | "
            f"Pauses: {shm_curr.consumer_pauses:10,d} ({pauses_per_s:+6.0f}/s)  "
            f"Paused: {shm_curr.paused_ms:7.1f}ms ({duty_pct:4.1f}%)"
        ))
    else:
        rows.append(box_row(
            f"SHM Gate : {st.dim('INACTIVE (optional LD_PRELOAD=libkettle_cuda_gate.so on :18081)')}"
        ))

    p_threads = profile_cfg.get("scheduler.decode_threads", str(len(decode_cpus)))
    p_mask = profile_cfg.get("scheduler.decode_cpu_mask", format_cpu_mask_hex(decode_cpus))
    p_nta = profile_cfg.get("env.KETTLE_USE_NTA", "0")
    p_sq = profile_cfg.get("env.KETTLE_SQ_PACER", "0")
    p_oh = profile_cfg.get("env.KETTLE_SQ_MAX_OVERHEAD_PCT", "8")
    p_quant = profile_cfg.get("quant_policy.recommended_quant", "KQ3S_64")
    rows.append(box_row(
        f"Profile  : -t {p_threads} -C {p_mask} | NTA={p_nta} | SQ_PACER={p_sq} (max_oh={p_oh}%) | Rec: {p_quant}"
    ))

    foot = " [q / Ctrl+C] Quit   [r] Reset Solo GPU Ref "
    f_rem = max(0, (w - 2) - len(foot) - 1)
    rows.append(f"{bl}{hz}{st.dim(foot)}{hz * f_rem}{br}")
    return "\n".join(rows)


def cmd_top(args: argparse.Namespace) -> int:
    st = make_style(no_color=args.no_color, ascii_only=args.ascii)
    prof = probe_system(coexist=True, shm_path=args.shm_path)
    profile_cfg = load_kettle_toml(args.profile)

    cfg_dec_cpus = parse_cpu_list(profile_cfg.get("scheduler.decode_cpus", ""))
    if not cfg_dec_cpus and profile_cfg.get("scheduler.decode_cpu_mask"):
        cfg_dec_cpus = mask_hex_to_cpus(profile_cfg["scheduler.decode_cpu_mask"])
    if not cfg_dec_cpus:
        p_non_res = prof.primary_p_cpus(exclude_reserved=True)
        cfg_dec_cpus = p_non_res[: min(4, len(p_non_res))] or [0]

    thermal_limit_c = float(profile_cfg.get("trueline.thermal_abort_c", str(args.max_temp_c)) or args.max_temp_c)

    gpu_ep = EndpointTracker("GPU", args.gpu_url)
    cpu_ep = EndpointTracker("CPU", args.cpu_url)
    nv_mon = NvidiaMonitor()

    prev_ticks = read_cpu_ticks_snapshot()
    if args.once or args.iterations == 1:
        time.sleep(0.08)

    _, _, startup_swap_mib, _ = read_live_mem_swap()
    prev_shm = read_shm_gate(args.shm_path)
    prev_shm_ts = time.perf_counter()

    solo_gpu_ewma = max(0.0, args.solo_gpu_tps)
    fixed_solo = args.solo_gpu_tps > 0.0
    history_tps: Deque[float] = collections.deque(maxlen=32)

    is_interactive = (not args.once) and (args.iterations != 1) and sys.stdout.isatty()
    stop_flag = False

    def _on_sig(signum: int, frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    old_sigint = signal.signal(signal.SIGINT, _on_sig)
    old_sigterm = signal.signal(signal.SIGTERM, _on_sig)

    stdin_fd: Optional[int] = None
    old_term_attr: Any = None
    if is_interactive and HAS_TERMIOS and sys.stdin.isatty():
        try:
            stdin_fd = sys.stdin.fileno()
            old_term_attr = termios.tcgetattr(stdin_fd)
            tty.setcbreak(stdin_fd)
        except Exception:
            stdin_fd = None
            old_term_attr = None

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    try:
        if is_interactive:
            sys.stdout.write("\033[?1049h\033[?25l\033[2J")
            sys.stdout.flush()

        it = 0
        while not stop_flag:
            it += 1
            now = time.perf_counter()

            f_gpu = executor.submit(gpu_ep.poll, now)
            f_cpu = executor.submit(cpu_ep.poll, now)
            f_rtr = executor.submit(poll_optional_router_solo_tps, args.router_url) if solo_gpu_ewma <= 0.0 else None
            curr_ticks = read_cpu_ticks_snapshot()
            mem_tot, mem_av, swap_mib, _ = read_live_mem_swap()
            temp_c = read_current_temp_c()
            gpu_hw = nv_mon.poll()
            shm_curr = read_shm_gate(args.shm_path)
            f_gpu.result()
            f_cpu.result()
            if f_rtr is not None:
                r_solo = f_rtr.result()
                if r_solo is not None and solo_gpu_ewma <= 0.0:
                    solo_gpu_ewma = r_solo

            shm_dt = max(1e-3, now - prev_shm_ts)
            ep_rate = max(0.0, (shm_curr.producer_epochs - prev_shm.producer_epochs) / shm_dt) if it > 1 else 0.0
            pa_rate = max(0.0, (shm_curr.consumer_pauses - prev_shm.consumer_pauses) / shm_dt) if it > 1 else 0.0
            pms_rate = max(0.0, (shm_curr.paused_ms - prev_shm.paused_ms) / shm_dt) if it > 1 else 0.0
            prev_shm = shm_curr
            prev_shm_ts = now

            cpu_tot_pct = compute_cpu_group_pct(prev_ticks, curr_ticks, None)
            cpu_dec_pct = compute_cpu_group_pct(prev_ticks, curr_ticks, cfg_dec_cpus)
            cpu_res_pct = compute_cpu_group_pct(prev_ticks, curr_ticks, prof.reserved_cpus) if prof.reserved_cpus else 0.0
            prev_ticks = curr_ticks

            db, solo_gpu_ewma = compute_dualbus_coexistence(
                gpu_tps=gpu_ep.live_tps,
                cpu_tps=cpu_ep.live_tps,
                gpu_busy=(gpu_ep.busy_slots > 0),
                cpu_busy=(cpu_ep.busy_slots > 0),
                solo_gpu_ewma=solo_gpu_ewma,
                fixed_solo=fixed_solo,
            )
            history_tps.append(db.combined_tps)

            cols = shutil.get_terminal_size((96, 28)).columns
            frame = render_top_frame(
                st=st,
                width=cols,
                prof=prof,
                profile_cfg=profile_cfg,
                gpu_ep=gpu_ep,
                cpu_ep=cpu_ep,
                db=db,
                history_tps=list(history_tps),
                cpu_tot_pct=cpu_tot_pct,
                cpu_dec_pct=cpu_dec_pct,
                cpu_res_pct=cpu_res_pct,
                decode_cpus=cfg_dec_cpus,
                temp_c=temp_c,
                thermal_limit_c=thermal_limit_c,
                mem_tot_gib=mem_tot,
                mem_av_gib=mem_av,
                swap_mib=swap_mib,
                swap_delta_mib=max(0.0, swap_mib - startup_swap_mib),
                gpu_hw=gpu_hw,
                shm_curr=shm_curr,
                epochs_per_s=ep_rate,
                pauses_per_s=pa_rate,
                paused_ms_per_s=pms_rate,
                interval_s=args.interval,
            )

            if is_interactive:
                cleared = "\n".join(ln + "\033[K" for ln in frame.splitlines())
                sys.stdout.write("\033[H" + cleared + "\033[J\n")
                sys.stdout.flush()
            else:
                print(frame)
                sys.stdout.flush()

            if args.once or (args.iterations > 0 and it >= args.iterations):
                break

            if stdin_fd is not None:
                rlist, _, _ = select.select([stdin_fd], [], [], max(0.1, args.interval))
                if rlist:
                    ch = os.read(stdin_fd, 1).decode("utf-8", errors="ignore").lower()
                    if ch in ("q", "\x03"):
                        break
                    if ch == "r":
                        solo_gpu_ewma = 0.0
                        fixed_solo = False
            else:
                time.sleep(max(0.1, args.interval))
    finally:
        executor.shutdown(wait=False)
        if stdin_fd is not None and old_term_attr is not None:
            try:
                termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_term_attr)
            except Exception:
                pass
        if is_interactive:
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
    return 0


# ---------------------------------------------------------------------------
# Built-In Zero-Disk Unit & Smoke Test Suite (`kettle selftest`)
# ---------------------------------------------------------------------------

class KettleCliSelfTests(unittest.TestCase):
    def test_cpu_mask_and_list_helpers(self) -> None:
        self.assertEqual(parse_cpu_list("0,2,4,6"), [0, 2, 4, 6])
        self.assertEqual(format_cpu_mask_hex([0, 2, 4, 6]), "0x55")
        self.assertEqual(mask_hex_to_cpus("0x55"), [0, 2, 4, 6])
        self.assertEqual(format_cpu_list([14, 15, 28, 29, 30, 31]), "14,15,28-31")
        self.assertEqual(format_cpu_mask_hex([14, 15, 28, 29, 30, 31]), "0xf000c000")

    def test_shm_gpu_gate_256b_abi_unpack(self) -> None:
        buf = bytearray(256)
        struct.pack_into("<QQ", buf, 0, KETTLE_SHM_MAGIC, 3_000_000_000)
        struct.pack_into("<Q", buf, 64, 9_000_000_000)
        struct.pack_into("<Q", buf, 128, 4200)
        struct.pack_into("<QQ", buf, 192, 850, 150_000_000)
        snap = unpack_shm_gate_bytes(bytes(buf))
        self.assertTrue(snap.present and snap.valid_magic)
        self.assertEqual(snap.producer_epochs, 4200)
        self.assertEqual(snap.consumer_pauses, 850)
        self.assertAlmostEqual(snap.paused_ms, 50.0, places=3)

    def test_decode_knee_selection_ddr4_vs_ddr5(self) -> None:
        p_cores = [0, 2, 4, 6, 8, 10, 12]
        ddr4_pts = [
            SweepPoint("1P", [0], 17.5, 16.0, 40.0),
            SweepPoint("2P", [0, 2], 29.8, 27.0, 41.0),
            SweepPoint("4P", [0, 2, 4, 6], 36.8, 35.5, 42.0),
            SweepPoint("6P", [0, 2, 4, 6, 8, 10], 37.9, 37.1, 43.0),
        ]
        self.assertEqual(select_optimal_decode_cpus(p_cores, ddr4_pts, coexist=True), [0, 2, 4, 6])

        ddr5_pts = [
            SweepPoint("1P", [0], 22.0, 20.0, 40.0),
            SweepPoint("2P", [0, 2], 41.0, 38.0, 41.0),
            SweepPoint("4P", [0, 2, 4, 6], 58.0, 55.0, 43.0),
            SweepPoint("6P", [0, 2, 4, 6, 8, 10], 72.0, 69.0, 45.0),
        ]
        self.assertEqual(select_optimal_decode_cpus(p_cores, ddr5_pts, coexist=True), [0, 2, 4, 6, 8, 10])

    def test_hybrid_raptor_lake_doctor_and_irq_collision(self) -> None:
        cpus: List[LogicalCpuInfo] = []
        for p in range(8):
            cpus.append(LogicalCpuInfo(p * 2, p, "P", True, 5500000))
            cpus.append(LogicalCpuInfo(p * 2 + 1, p, "P", False, 5500000))
        for e in range(16):
            cpus.append(LogicalCpuInfo(16 + e, 8 + e, "E", True, 4300000))
        prof = SystemProfile(
            hostname="raptorlake-ddr4-sim",
            os_name="linux",
            arch="x86_64",
            cpu_model="13th Gen Intel(R) Core(TM) i9-13900KF",
            is_hybrid=True,
            physical_p_cores=8,
            physical_e_cores=16,
            logical_threads=32,
            cpus=cpus,
            isa={"avx2", "fma", "f16c", "gfni", "avx_vnni", "waitpkg"},
            sram_total_mib=68.0,
            dram_type="DDR4",
            dram_speed_mts=3200,
            lockdown_mode="integrity",
            perf_paranoid=2,
            rdpmc_mode=2,
            pmu_core_type=4,
            thp_mode="madvise",
            ram_total_gib=30.62,
            ram_avail_gib=17.92,
            swap_used_mib=12.0,
            pkg_temp_c=44.0,
            max_core_temp_c=46.0,
            gpu_names=["NVIDIA GeForce RTX 3090 Ti"],
            gpu_irqs=[GpuIrqInfo(irq=155, driver="nvidia", affinity_cpus=[2])],
        )
        prof.reserved_cpus = compute_reserved_cpus(prof, coexist=True)
        self.assertEqual(prof.reserved_cpus, [14, 15, 28, 29, 30, 31])
        self.assertEqual(prof.kernel_tier(), "gfni-vnni")

        checks = {c.name: c for c in evaluate_doctor_checks(prof, thermal_limit_c=78.0)}
        self.assertEqual(checks["ISA & Kernel Tier"].status, "PASS")
        self.assertEqual(checks["PMU & Zero-Root rdpmc"].status, "PASS")
        self.assertEqual(checks["MSR 0x1A4 & Lockdown"].status, "PASS")
        self.assertEqual(checks["GPU & PCIe IRQ Affinity"].status, "WARN")
        self.assertIn("/proc/irq/155/smp_affinity_list", checks["GPU & PCIe IRQ Affinity"].fix)

        prof.gpu_irqs = [GpuIrqInfo(irq=155, driver="nvidia", affinity_cpus=[14])]
        checks2 = {c.name: c for c in evaluate_doctor_checks(prof, thermal_limit_c=78.0)}
        self.assertEqual(checks2["GPU & PCIe IRQ Affinity"].status, "PASS")

    def test_live_ephemeral_endpoint_tracker_poll(self) -> None:
        state = {"toks": 100}

        class _MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *a: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    body = (
                        f"llamacpp:tokens_predicted_total {state['toks']}\n"
                        "llamacpp:predicted_tokens_seconds 96.5\n"
                        "llamacpp:requests_processing 1\n"
                    ).encode()
                elif self.path == "/slots":
                    body = json.dumps([{"id": 0, "is_processing": True, "n_decoded": state["toks"]}]).encode()
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "Qwen3-30B-A3B-KLAT_E8_128.gguf"}]}).encode()
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.HTTPServer(("127.0.0.1", 0), _MockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            ep = EndpointTracker("CPU", f"http://127.0.0.1:{port}")
            ep.poll(10.0)
            self.assertTrue(ep.online)
            self.assertEqual(ep.model_id, "Qwen3-30B-A3B-KLAT_E8_128")
            self.assertEqual((ep.busy_slots, ep.total_slots), (1, 1))
            state["toks"] = 196
            ep.poll(11.0)
            self.assertAlmostEqual(ep.live_tps, 96.0, places=1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_live_host_probe_quick_tune_and_hud_render(self) -> None:
        prof = probe_system(coexist=True)
        self.assertGreaterEqual(prof.logical_threads, 1)
        tr = run_tune_sweep(
            prof, thermal_abort_c=78.0, max_seconds=6.0, quick=True,
            coexist=True, probe_coexist=False, use_kettle_bench=False,
        )
        if tr.thermal_aborted:
            self.skipTest(tr.thermal_abort_reason)
        self.assertGreater(tr.peak_read_gbps, 1.0)
        toml_s = render_profile_toml(prof, tr, 78.0)
        parsed = parse_kettle_toml_text(toml_s)
        self.assertEqual(parsed["env.KETTLE_USE_NTA"], "0")
        self.assertIn(parsed["quant_policy.recommended_quant"], ("KLAT_E8_128", "KQ3S_64", "Q3_K_M"))
        if not e8_allowed_on_host(prof):
            self.assertNotEqual(parsed["quant_policy.recommended_quant"], "KLAT_E8_128")
            self.assertNotIn("KLAT_E8_128", toml_s)
        self.assertTrue(parsed["scheduler.decode_cpu_mask"].startswith("0x"))

        for color_on in (False, True):
            st = Style(enabled=color_on, ascii_only=not color_on)
            gpu_ep = EndpointTracker("GPU", "http://127.0.0.1:18081", online=True, model_id="Glimmer-30B", busy_slots=1, total_slots=4, live_tps=96.50)
            cpu_ep = EndpointTracker("CPU", "http://127.0.0.1:18082", online=True, model_id="Qwen3-KLAT_E8_128", busy_slots=1, total_slots=2, live_tps=7.35)
            db, _ = compute_dualbus_coexistence(96.50, 7.35, True, True, 97.10, fixed_solo=True)
            for cols in (80, 104):
                hud = render_top_frame(
                    st, cols, prof, parsed, gpu_ep, cpu_ep, db, [96.5, 103.85],
                    28.0, 95.0, 4.0, tr.decode_cpus, 55.0, 78.0, 32.0, 18.0, 0.0, 0.0,
                    GpuHwStat(present=True, name="RTX 3090 Ti", util_pct=91.0, mem_used_mib=21000, mem_total_mib=24564, power_w=310, temp_c=64),
                    ShmGateSnapshot(present=True, valid_magic=True, producer_epochs=1000, consumer_pauses=200, paused_ms=12.4),
                    400.0, 150.0, 4.2, 1.0,
                )
                for ln in hud.splitlines():
                    self.assertEqual(visible_len(ln), cols)


def cmd_selftest(args: argparse.Namespace) -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(KettleCliSelfTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="kettle",
        description="UsualKettle TrueLine v3 Zero-Config CLI (doctor | tune | top | rename)",
    )
    ap.add_argument("--version", action="version", version=f"kettle {VERSION}")
    sub = ap.add_subparsers(dest="subcommand")

    # kettle doctor
    p_doc = sub.add_parser("doctor", help="Hardware, ISA, MSR/PMU, IRQ, THP, swap & thermal scorecard")
    p_doc.add_argument("--max-temp-c", type=float, default=default_thermal_limit_c(), help="Primary thermal target in C (default 78, max 80)")
    p_doc.add_argument("--no-coexist", action="store_true", help="Evaluate for solo CPU mode (no GPU core reservation)")
    p_doc.add_argument("--shm-path", default=KETTLE_SHM_PATH, help="Path to KettleGpuGateShm")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    p_doc.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    # kettle tune
    p_tune = sub.add_parser("tune", help="Fast (~30s, temp-guarded) bandwidth sweep -> ~/.config/usualkettle/profile.toml")
    p_tune.add_argument("--out", default=DEFAULT_PROFILE_PATH, help=f"Output TOML path or '-' for stdout (default: {DEFAULT_PROFILE_PATH})")
    p_tune.add_argument("--thermal-abort", type=float, default=default_thermal_limit_c(), help="Immediate thermal abort limit in C (default 78, max 80)")
    p_tune.add_argument("--max-seconds", type=float, default=28.0, help="Hard wall-clock time budget in seconds (default: 28.0)")
    p_tune.add_argument("--quick", action="store_true", help="Fast ~2-3s sweep for smoke runs / CI")
    p_tune.add_argument("--no-coexist", action="store_true", help="Tune for solo CPU without reserving GPU housekeeping cores")
    p_tune.add_argument("--probe-coexist", action="store_true", help="Force live coexistence probe if :18081 GPU is online")
    p_tune.add_argument("--skip-coexist-probe", action="store_true", help="Skip live :18081 coexistence probe")
    p_tune.add_argument("--no-kettle-bench", action="store_true", help="Use stdlib bandwidth sweep only (skip build/kettle-bench)")
    p_tune.add_argument("--gpu-model", default="", help="Exact model ID for live probes")
    p_tune.add_argument("--gpu-url", default="", help="Primary GPU server URL for coexistence probe")
    p_tune.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    # kettle top
    p_top = sub.add_parser("top", help="Live ANSI dual-bus GPU+CPU tok/s, GPU dip %%, SHM gate & silicon HUD")
    p_top.add_argument("--gpu-url", default="http://127.0.0.1:18081", help="Primary GPU OpenAI server (:18081)")
    p_top.add_argument("--cpu-url", default="http://127.0.0.1:18082", help="Sidecar CPU OpenAI server (:18082)")
    p_top.add_argument("--router-url", default="http://127.0.0.1:18080", help="Optional kettle-router URL (:18080)")
    p_top.add_argument("--profile", default=DEFAULT_PROFILE_PATH, help="Path to profile.toml")
    p_top.add_argument("--shm-path", default=KETTLE_SHM_PATH, help="Path to /dev/shm/kettle_gpu_gate_v1")
    p_top.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1.0)")
    p_top.add_argument("--once", action="store_true", help="Print a single HUD snapshot and exit")
    p_top.add_argument("-n", "--iterations", type=int, default=0, help="Exit after N refresh ticks (0 = continuous)")
    p_top.add_argument("--solo-gpu-tps", type=float, default=0.0, help="Seed fixed solo GPU tok/s reference for dip %%")
    p_top.add_argument("--max-temp-c", type=float, default=default_thermal_limit_c(), help="Thermal warning threshold in C (default 78, max 80)")
    p_top.add_argument("--ascii", action="store_true", help="Use pure 7-bit ASCII borders and bars")
    p_top.add_argument("--no-color", action="store_true", help="Disable ANSI colors")

    rename = sub.add_parser("rename", help="Rename a Python parameter without model inference")
    rename.add_argument("old")
    rename.add_argument("new")
    rename.add_argument("source", nargs="?", default="-", help="UTF-8 file or - for stdin")
    rename.add_argument("--check", metavar="REPLY", help="validate a reply file instead of printing code")

    # kettle selftest
    sub.add_parser("selftest", help="Run built-in zero-dependency unit and live smoke tests")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.subcommand == "rename":
        if __package__:
            from . import kettle_rename
        else:
            import kettle_rename
        return kettle_rename.run(args)
    if args.subcommand == "doctor":
        return cmd_doctor(args)
    if args.subcommand == "tune":
        return cmd_tune(args)
    if args.subcommand == "top":
        return cmd_top(args)
    if args.subcommand == "selftest":
        return cmd_selftest(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
