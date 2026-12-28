"""Offline checks for the cgroup v2 preflight. No system services are queried."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch


spec = spec_from_file_location("memory_check", Path(__file__).resolve().parents[1] /
                               "tools" / "kettle_memory_check.py")
check = module_from_spec(spec)
spec.loader.exec_module(check)


class MemoryCheckTest(unittest.TestCase):
    def setUp(self):
        self.files = {"/proc/meminfo": b"SwapTotal: 0 kB\nMemAvailable: 2097152 kB\n"}
        self.units = {}
        self.now = 42.0
        self.change = lambda: None
        for pid, unit in [(11, "glimmer.service"), (12, "usualkettle.service")]:
            group = "/system.slice/" + unit
            self.units[unit] = (f"ActiveState=active\nSubState=running\nMainPID={pid}\n"
                                f"ControlGroup={group}\nInvocationID={pid:032x}\n")
            prefix = f"/proc/{pid}/"
            self.files[prefix + "stat"] = (f"{pid} (space ) here) S " + "0 " * 18 + "1234 5").encode()
            self.files[prefix + "cgroup"] = f"0::{group}\n".encode()
            self.files[prefix + "environ"] = (b"PRIVATE=must-remain-private\0LLAMA_ARG_CACHE_RAM=512\0"
                                              + (b"LLAMA_ARG_LOAD_MODE=none\0" if pid == 12 else b""))
            self.files[prefix + "cmdline"] = b"llama-server\0-m\0model.gguf\0"
            if pid == 12:
                self.files[prefix + "maps"] = b"001-002 r-xp 000 00:00 1 /usr/bin/llama-server\n"
            self.files[prefix + "io"] = b"read_bytes: 250000000\n"
            base = "/sys/fs/cgroup" + group + "/"
            self.files[base + "cgroup.procs"] = f"{pid}\n".encode()
            self.files[base + "memory.swap.max"] = b"0\n"
            self.files[base + "memory.swap.current"] = b"0\n"
            self.files[base + "memory.events"] = b"low 5\noom 0\noom_kill 0\n"
            self.files[base + "memory.stat"] = b"workingset_refault_file 9000\n"
            self.files[base + "cpu.stat"] = b"usage_usec 4000000\n"
        self.cpu = base

    def read(self, path):
        if str(path) not in self.files:
            raise PermissionError("must-remain-private " + str(path))
        return self.files[str(path)]

    def show(self, cmd, **kwargs):
        self.assertEqual(cmd[:2], ["systemctl", "show"])
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
        return subprocess.CompletedProcess(cmd, 0, self.units[cmd[-1]])

    def sleep(self, interval):
        self.now += interval
        self.change()

    def run_cli(self, *flags, status=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(check.subprocess, "run", self.show), \
                patch.object(Path, "read_bytes", lambda p: self.read(p)), \
                patch.object(Path, "read_text", lambda p, **kw: self.read(p).decode()), \
                patch.object(check, "time") as clock, \
                redirect_stdout(stdout), redirect_stderr(stderr):
            clock.sleep = self.sleep
            clock.monotonic.side_effect = lambda: self.now
            try:
                rc = check.main(["--json", *flags])
            except SystemExit as exc:
                rc = exc.code
        output = stdout.getvalue()
        for forbidden in ("must-remain-private", "/proc", "/sys", "system.slice", "InvocationID"):
            self.assertNotIn(forbidden, output + stderr.getvalue())
        self.assertEqual(rc, status, output)
        if status != 2:
            report = json.loads(output)
            self.assertEqual(report["ok"], status == 0)
            self.assertEqual(bool(report["failures"]), status != 0)
            return report

    def test_idle_at_memory_floor_and_disabled_cache(self):
        result = self.run_cli("--cache-ceiling-mib", "512")
        self.assertEqual(result["min_available_mib"], 2048)
        self.assertEqual(result["interval_s"], 5.0)
        self.assertEqual(result["activity"], "low_cpu_activity")
        for pid in (11, 12):
            path = f"/proc/{pid}/environ"
            self.files[path] = self.files[path].replace(b"512", b"0")
        self.assertEqual(self.run_cli("--cache-ceiling-mib", "0")["cpu_cache_mib"], 0)

    def test_cli_override_and_resident_cpu_model(self):
        for pid, bad in ((11, b"-cram\0-1"), (12, b"--load-mode=mmap"),
                         (11, b"--cache-ram=8192"), (12, b"-lm\0auto")):
            key = f"/proc/{pid}/cmdline"
            with patch.dict(self.files, {key: self.files[key] + bad}):
                self.run_cli(status=1)
        self.files["/proc/11/maps"] = b"/must-remain-private.gguf"
        self.run_cli()
        self.files["/proc/12/maps"] = b"/must-remain-private.GGUF (deleted)"
        self.run_cli(status=1)

    def test_optional_checkpoint_limit(self):
        self.run_cli("--checkpoint-ceiling", "4", status=1)
        for pid in (11, 12):
            self.files[f"/proc/{pid}/environ"] += b"LLAMA_ARG_CTX_CHECKPOINTS=4\0"
        self.run_cli("--checkpoint-ceiling", "4")
        self.run_cli("--checkpoint-ceiling", "3", status=1)
        self.files["/proc/11/cmdline"] += b"--swa-checkpoints\0" b"32"
        self.run_cli("--checkpoint-ceiling", "4", status=1)

    def test_active_counter_growth_at_cutoffs(self):
        self.change = lambda: self.files.update({
            self.cpu + "memory.stat": b"workingset_refault_file 11048",
            self.cpu + "cpu.stat": b"usage_usec 8000000",
            "/proc/12/io": b"read_bytes: 283554432",
        })
        result = self.run_cli("--interval", "2")
        self.assertEqual(result["file_refaults_per_sec"], 1024)
        self.assertEqual(result["read_mib_per_sec"], 16)
        self.assertEqual(result["cpu_pct_one_core"], 200)
        self.assertEqual(result["activity"], "cpu_active")

    def test_refaults_and_reads_fail_independently(self):
        for file, update, issue in [
            (self.cpu + "memory.stat", b"workingset_refault_file 9006", "cpu_file_refault_rate"),
            ("/proc/12/io", b"read_bytes: 255242881", "cpu_read_rate"),
        ]:
            with self.subTest(file=file), patch.dict(self.files):
                self.change = lambda: self.files.update({file: update})
                r = self.run_cli("--max-refaults-per-sec", "1", "--max-read-mib-per-sec", "1", status=1)
                self.assertEqual(r["failures"], [issue])

    def test_host_bounds_both_samples(self):
        for bad in (b"SwapTotal: 1 kB\nMemAvailable: 4000000 kB", b"SwapTotal: 0 kB\nMemAvailable: 2097151 kB",
                    b"SwapTotal: 0 kB", b"SwapTotal: 0 kB\nMemAvailable: 3000000 MiB"):
            with self.subTest(bad=bad), patch.dict(self.files):
                self.change = lambda: self.files.update({"/proc/meminfo": bad})
                self.run_cli(status=1)

    def test_unaccounted_workers(self):
        for value in (b"", b"13\n", b"12\n13\n"):
            with self.subTest(value=value), patch.dict(self.files, {self.cpu + "cgroup.procs": value}):
                self.assertEqual(self.run_cli(status=1)["failures"], ["cpu_unexpected_workers"])

    def test_per_unit_swap_and_oom(self):
        for unit in self.units:
            for file, raw in (("memory.swap.current", b"1"), ("memory.swap.max", b"max"),
                              ("memory.swap.max", b"4096"), ("memory.events", b"oom 1\noom_kill 0"),
                              ("memory.events", b"oom 0\noom_kill 0\noom_group_kill 1"),
                              ("memory.events", b"oom 0\noom_kill 1"), ("memory.events", b"oom 0")):
                key = "/sys/fs/cgroup/system.slice/" + unit + "/" + file
                with self.subTest(key=key, raw=raw), patch.dict(self.files, {key: raw}):
                    self.run_cli(status=1)

    def test_cache_and_cpu_load_policy(self):
        for pid in (11, 12):
            path = f"/proc/{pid}/environ"
            env = self.files[path]
            for bad in (b"-1", b"1025", b"", b"512M", b"must-remain-private", b"0\0LLAMA_ARG_CACHE_RAM=512"):
                with self.subTest(pid=pid, value=bad), patch.dict(self.files, {path:env.replace(b"512",bad)}):
                    self.run_cli(status=1)
        self.run_cli("--cache-ceiling-mib", "511", status=1)
        self.files["/proc/12/environ"] = b"LLAMA_ARG_CACHE_RAM=512\0"
        self.run_cli(status=1)
        self.files["/proc/12/environ"] += b"LLAMA_ARG_LOAD_MODE=mmap\0"
        self.run_cli(status=1)

    def test_restart_reuse_and_counter_rollback(self):
        for key, raw in (("/proc/11/stat", self.files["/proc/11/stat"].replace(b"1234", b"2345")),
                         ("/proc/12/cgroup", b"0::/elsewhere"), ("/proc/12/io", b"read_bytes: 0"),
                         (self.cpu + "memory.stat", b"workingset_refault_file 8999"),
                         (self.cpu + "cpu.stat", b"usage_usec 3999999")):
            with self.subTest(key=key), patch.dict(self.files):
                self.change = lambda: self.files.update({key: raw})
                self.run_cli(status=1)
        self.change = lambda: self.units.update({"glimmer.service": self.units["glimmer.service"].replace(
            f"{11:032x}", f"{13:032x}")})
        self.assertEqual(self.run_cli(status=1)["failures"], ["gpu_restarted"])

    def test_missing_data_never_passes(self):
        for key in list(self.files):
            if key == "/proc/11/io" or ("glimmer.service/" in key and key.endswith(("memory.stat", "cpu.stat"))):
                continue
            with self.subTest(key=key), patch.dict(self.files):
                del self.files[key]
                self.run_cli(status=1)

    def test_inactive_unit_and_systemctl_failure(self):
        before = self.units["usualkettle.service"]
        self.units["usualkettle.service"] = before.replace("running", "dead")
        self.run_cli(status=1)
        def timeout(*a, **kw):
            raise subprocess.TimeoutExpired("must-remain-private", 5)
        self.show = timeout
        self.run_cli(status=1)

    def test_same_sample_restart(self):
        show = self.show
        calls = []
        def restarting(cmd, **kwargs):
            result = show(cmd, **kwargs)
            if calls:
                result.stdout = result.stdout.replace(f"{11:032x}", f"{20:032x}")
            calls.append(1)
            return result
        self.show = restarting
        self.assertEqual(self.run_cli(status=1)["failures"], ["gpu_restarted"])

    def test_plain_output_and_unit_overrides(self):
        self.units = {"primary.service": self.units["glimmer.service"],
                      "sidecar.service": self.units["usualkettle.service"]}
        out = io.StringIO()
        with patch.object(check.subprocess, "run", self.show), \
                patch.object(Path, "read_bytes", lambda p: self.read(p)), \
                patch.object(Path, "read_text", lambda p, **kw: self.read(p).decode()), \
                patch.object(check, "time") as clock, redirect_stdout(out):
            clock.sleep = self.sleep
            clock.monotonic.side_effect = lambda: self.now
            self.assertEqual(check.main(["--gpu-unit","primary.service","--cpu-unit","sidecar.service"]), 0)
        self.assertTrue(out.getvalue().startswith("PASS "))
        for value in ("must-remain-private", "primary.service", "sidecar.service", "/proc", "/sys"):
            self.assertNotIn(value, out.getvalue())

    def test_invalid_options_do_not_run(self):
        for flag, val in [("--gpu-unit","/proc/must-remain-private"), ("--interval", "must-remain-private"),
                          ("--interval", "0"), ("--interval", "nan"), ("--cache-ceiling-mib", "1025"),
                          ("--max-refaults-per-sec", "inf"), ("--max-read-mib-per-sec", "-1")]:
            self.run_cli(flag, val, status=2)


if __name__ == "__main__":
    unittest.main()
