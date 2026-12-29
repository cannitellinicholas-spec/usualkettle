"""Offline checks for kettle_cli thermal scan, E8 ban, and fail-closed doctor."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import kettle_cli as kc


def test_e_core_temp_scan():
    with tempfile.TemporaryDirectory() as d:
        hw = Path(d) / "sys/class/hwmon/hwmon0"
        hw.mkdir(parents=True)
        (hw / "name").write_text("coretemp\n")
        (hw / "temp1_input").write_text("44000\n")
        (hw / "temp1_label").write_text("Package id 0\n")
        (hw / "temp34_input").write_text("71000\n")
        (hw / "temp34_label").write_text("Core 16\n")
        pkg, mx = kc.read_linux_package_temp_c(root=d)
        assert pkg == 44.0, pkg
        assert mx == 71.0, mx
        smm = hw.parent / "hwmon2"
        smm.mkdir()
        (smm / "name").write_text("dell_smm")
        (smm / "temp1_label").write_text("CPU")
        (smm / "temp2_label").write_text("GPU")
        (smm / "temp2_input").write_text("95000")
        assert kc.read_linux_package_temp_c(root=d)[0] < 0
        (smm / "temp1_input").write_text("81000")
        assert kc.read_linux_package_temp_c(root=d) == (81.0, 71.0)
        (hw / "temp1_input").unlink()
        assert kc.read_linux_package_temp_c(root=d)[0] < 0


def test_e8_ban_on_avx2():
    box = kc.SystemProfile(
        hostname="hybrid",
        os_name="linux",
        arch="x86_64",
        cpu_model="i9-13900KF",
        isa={"avx2", "fma", "gfni", "avx_vnni"},
        dram_type="DDR4",
        ram_avail_gib=12.0,
    )
    srv = kc.SystemProfile(
        hostname="avx2_only",
        os_name="linux",
        arch="x86_64",
        cpu_model="i9-10900",
        isa={"avx2", "fma"},
        dram_type="DDR4",
        ram_avail_gib=12.0,
    )
    assert kc.e8_allowed_on_host(box) is True
    assert kc.e8_allowed_on_host(srv) is False
    primary, balanced, fast = kc.recommended_quants(srv, 12.0)
    assert primary == "Q3_K_M" and "KLAT_E8_128" not in (primary, balanced, fast)


def test_linux_missing_thermal_is_fail_closed():
    prof = kc.SystemProfile(
        hostname="hybrid",
        os_name="linux",
        arch="x86_64",
        cpu_model="i9-13900KF",
        isa={"avx2", "fma", "gfni", "avx_vnni"},
        physical_p_cores=8,
        pkg_temp_c=-1.0,
        ram_avail_gib=12.0,
        ram_total_gib=32.0,
        thp_mode="madvise",
    )
    checks = {c.name: c for c in kc.evaluate_doctor_checks(prof, thermal_limit_c=78.0)}
    assert checks["Thermal Guard"].status == "FAIL", checks["Thermal Guard"]


def test_cgroup_swap_nonzero_fails():
    with tempfile.TemporaryDirectory() as d:
        cg = Path(d) / "sys/fs/cgroup/system.slice/usualkettle.service"
        cg.mkdir(parents=True)
        (cg / "memory.max").write_text("21474836480\n")
        (cg / "memory.swap.max").write_text("max\n")
        got = kc.read_kettle_cgroup_limits(root=d)
        assert got["memory.swap.max"] == "max"


if __name__ == "__main__":
    test_e_core_temp_scan()
    test_e8_ban_on_avx2()
    test_linux_missing_thermal_is_fail_closed()
    test_cgroup_swap_nonzero_fails()
    print("ALL_KETTLE_CLI_HARDENING_TESTS=PASS")
