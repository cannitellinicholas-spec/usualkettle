"""Offline checks for TrueLine pwm scan and overlap gate helpers."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import run_trueline_suite as tls


def test_pwm_enable_does_not_crash():
    with tempfile.TemporaryDirectory() as d:
        hw = Path(d) / "hwmon0"
        hw.mkdir()
        (hw / "name").write_text("coretemp\n")
        (hw / "temp1_input").write_text("44000\n")
        (hw / "pwm1").write_text("128\n")
        (hw / "pwm1_enable").write_text("1\n")
        (hw / "pwm1_mode").write_text("1\n")
        sensors = tls.collect_hwmon_sensors(Path(d))
        assert sensors["coretemp"]["pwm1"] == 128
        assert "pwm1_enable" not in sensors["coretemp"]
        assert "pwm1_mode" not in sensors["coretemp"]


def test_overlap_parser_and_threshold():
    stdout = (
        "Overlap: 96.4%\n"
        "Solo GPU: 90.00 chunks/s  ITL p50/p95 10.0/12.0 ms\n"
        "Solo CPU: 8.00 chunks/s  ITL p50/p95 20.0/30.0 ms\n"
        "Concurrent GPU: 89.00 chunks/s (-1.11% vs solo, ITL p50/p95 10.1/12.2 ms)\n"
        "Concurrent CPU: 7.90 chunks/s (-1.25% vs solo, ITL p50/p95 21.0/31.0 ms)\n"
    )
    parsed = tls.parse_dualbus_stdout(stdout)
    assert parsed["overlap_pct"] == 96.4
    low = stdout.replace("96.4%", "16.1%")
    parsed_low = tls.parse_dualbus_stdout(low)
    assert parsed_low["overlap_pct"] == 16.1
    assert parsed_low["overlap_pct"] < 95.0


if __name__ == "__main__":
    test_pwm_enable_does_not_crash()
    test_overlap_parser_and_threshold()
    print("ALL_TRUELINE_HARDENING_TESTS=PASS")
