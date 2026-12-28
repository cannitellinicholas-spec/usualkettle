"""Strict admission checks with a synthetic clock, no device reads or upstreams."""

import io
import json
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


spec = spec_from_file_location("_governor_router", Path(__file__).resolve().parents[1] /
                               "tools" / "kettle_router.py")
router = module_from_spec(spec)
with patch.dict(sys.modules, {spec.name: router}):
    spec.loader.exec_module(router)
State = router.GovernorState


class GovernorTest(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        clock = SimpleNamespace(monotonic=lambda: self.now, perf_counter=lambda: self.now)
        self.replace(router, "time", clock)
        self.sensors = Mock(startup_swap_mib=0.0, _os="linux", _cpu_inputs=["synthetic"])
        self.sensors.read_cpu_temp_c.return_value = 55.0
        self.sensors.read_smc_snapshot.return_value = {}
        self.sensors.read_mem_and_swap.return_value = (8.0, 0.0)
        self.sensors.read_gpu_telemetry.return_value = (0.0, 30.0, False)
        self.replace(router, "HardwareSensors", lambda: self.sensors)
        self.connect = Mock(side_effect=AssertionError("unexpected upstream request"))
        self.replace(router.KeepAlivePool, "acquire", self.connect)
        self.addCleanup(self.connect.assert_not_called)
        self.new_router()

    def replace(self, obj, name, value):
        change = patch.object(obj, name, value)
        change.start()
        self.addCleanup(change.stop)

    def new_router(self, **options):
        self.cfg = router.GovernorConfig(strict_coexistence=True, check_slot_occupancy=False, **options)
        self.cpu = router.BackendSlot("cpu-local", "http://cpu.invalid", "cpu", "test", True, 2, 10)
        self.gpu = router.BackendSlot("gpu-local", "http://gpu.invalid", "gpu", "test", True, 4, 100)
        self.core = router.KettleRouterCore({s.slot_id: s for s in (self.cpu, self.gpu)}, self.cfg)

    def poll(self, temp=55.0, advance=0.0):
        self.now += advance
        self.sensors.read_cpu_temp_c.return_value = temp
        self.core._evaluate_governor_step()

    def chain(self, target="cpu"):
        slots, _, _ = self.core.build_candidate_chain(
            {"model": "kettle/auto", "messages": [{"role": "user", "content": "test"}]},
            {"X-Kettle-Target": target})
        return [s.slot_id for s in slots]

    def request(self, method, path, body=None, target="cpu"):
        # Exercise the real handler without constructing an HTTP server or opening a socket.
        handler = object.__new__(router.KettleRequestHandler)
        handler.path = path
        handler.server = SimpleNamespace(router=self.core)
        data = json.dumps(body or {}).encode()
        handler.headers = {"Content-Length": str(len(data)), "X-Kettle-Target": target}
        handler.rfile = io.BytesIO(data)
        handler._set_nodelay = Mock()
        handler._send_json = Mock()
        getattr(handler, "do_" + method)()
        handler._send_json.assert_called_once()
        return handler._send_json.call_args.args

    def assert_locked(self):
        self.assertTrue(self.core.host_hard_lockout)
        for target in ("gpu", "cpu", "mesh"):
            self.assertEqual(self.chain(target), [])
        for slot in (self.cpu, self.gpu):
            self.assertFalse(self.core.try_acquire_slot(slot, force_fresh_eval=True))
            self.assertEqual(slot.active_requests, 0)

    def test_startup_and_configuration_limits(self):
        self.assertEqual(self.chain(), [])
        self.assertEqual((self.cpu.max_conc, self.gpu.max_conc), (1, 2))
        self.assertEqual(self.cfg.max_gpu_slowdown_pct, 1.7)
        self.assertEqual(self.cfg.host_thermal_limit_c, 80.0)
        self.assertGreaterEqual(self.cfg.min_mem_avail_gib, 2.0)
        self.poll()
        self.assertEqual(self.core.state, State.COEXIST_FULL)
        self.assertEqual(self.chain(), ["cpu-local", "gpu-local"])

    def test_thermal_boundaries_and_no_forced_fallback(self):
        self.poll()
        self.poll(76.0)
        self.assertEqual(self.chain(), ["gpu-local"])
        self.assertFalse(self.core.try_acquire_slot(self.cpu))
        self.poll(80.0)
        self.assert_locked()
        for target, model in (("cpu", "kettle/sidecar-cpu"), ("gpu", "kettle/fast-gpu"),
                              ("mesh", "kettle/mesh-cpu")):
            status, _ = self.request("POST", "/v1/chat/completions", {"model": model}, target)
            self.assertEqual(status, 503)
        self.poll(77.0, advance=120.0)
        self.assert_locked()

    def test_lockout_sentinel_overrides_clean_sensors(self):
        self.poll()
        self.cfg.thermal_lockout_file = "synthetic.lock"
        exists = Mock(return_value=True)
        self.replace(router, "os", SimpleNamespace(path=SimpleNamespace(exists=exists)))
        self.assertFalse(self.core.try_acquire_slot(self.gpu, force_fresh_eval=True))
        exists.assert_called_with("synthetic.lock")
        self.assert_locked()

    def test_unknown_temperature_blocks_both_paths(self):
        for value in (-1.0, float("nan"), float("inf"), 131.0):
            with self.subTest(temp=value):
                self.new_router()
                self.poll(value)
                self.assert_locked()
                self.poll(value, advance=120.0)
                self.assert_locked()

    def test_unknown_memory_or_any_swap_blocks_sidecar(self):
        for mem, swap in ((-1, 0), (0, 0), (float("nan"), 0), (1.99, 0),
                          (8, -1), (8, float("nan")), (8, 0.01)):
            with self.subTest(mem=mem, swap=swap):
                self.new_router()
                self.sensors.read_mem_and_swap.return_value = (8.0, 0.0)
                self.poll()
                self.sensors.read_mem_and_swap.return_value = (mem, swap)
                self.assertFalse(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True))
                self.assertNotIn("cpu-local", self.chain("mesh"))

    def test_stale_sample_must_be_refreshed_on_reservation(self):
        self.poll()
        self.assertIn("cpu-local", self.chain())
        self.now += self.cfg.telemetry_max_age_s + 0.1
        self.sensors.read_cpu_temp_c.return_value = 81.0
        self.assertFalse(self.core.try_acquire_slot(self.cpu))
        self.assert_locked()

    def test_spike_after_candidate_selection_is_caught_inside_request(self):
        self.poll()
        self.sensors.read_cpu_temp_c.return_value = 81.0
        status, _ = self.request("POST", "/v1/chat/completions", {"model": "kettle/sidecar-cpu"})
        self.assertEqual(status, 503)
        self.assert_locked()

    def test_concurrent_reservations_and_gpu_only_overflow(self):
        self.poll()
        for slot, limit in ((self.gpu, 2), (self.cpu, 1)):
            start = threading.Barrier(8, timeout=5)

            def reserve():
                start.wait()
                return self.core.try_acquire_slot(slot, force_fresh_eval=True)

            with ThreadPoolExecutor(max_workers=8) as pool:
                attempts = [pool.submit(reserve) for _ in range(8)]
                self.assertEqual(sum(f.result(timeout=5) for f in attempts), limit)
            self.assertEqual(slot.active_requests, limit)
            if slot is self.gpu:
                self.assertEqual(self.chain("gpu"), [])
                self.assertEqual(self.cpu.active_requests, 0)
        self.assertEqual(self.chain(), [])

    def test_recovery_requires_distinct_polls_even_during_request_burst(self):
        self.new_router(poll_interval_s=1.0, recovery_clean_samples=3)
        self.poll()
        self.poll(81.0)
        self.poll(advance=21.0)
        for _ in range(5):
            self.assertFalse(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True))
        self.poll(advance=0.75)
        self.assertTrue(self.core.host_hard_lockout)
        self.poll(advance=0.25)
        self.assertTrue(self.core.host_hard_lockout)
        self.poll(advance=1.0)
        self.assertEqual(self.core.state, State.COEXIST_FULL)
        self.assertTrue(self.core.try_acquire_slot(self.cpu))

    def test_recovery_requires_cooldown_and_an_unbroken_clean_streak(self):
        self.poll()
        self.poll(80.0)
        for _ in range(3):
            self.poll(advance=self.cfg.poll_interval_s)
        self.assertTrue(self.core.host_hard_lockout)
        self.poll(73.0, advance=21.0)  # Below shed, above the recovery threshold.
        for _ in range(2):
            self.poll(advance=self.cfg.poll_interval_s)
            self.assertTrue(self.core.host_hard_lockout)
        self.poll(advance=self.cfg.poll_interval_s)
        self.assertFalse(self.core.host_hard_lockout)
        self.assertEqual(self.core.state, State.COEXIST_FULL)

    def record_concurrent(self, tps, itl_ms=10.0):
        self.gpu.active_requests = 1
        self.gpu.record_success(ttft=25.0, itls=[itl_ms] * 12, decode_tps=tps,
                                was_concurrent=True, gen_tokens=12)
        self.poll()

    def test_slowdown_ceiling_is_inclusive_and_stricter_limits_still_apply(self):
        for limit, actual, allowed in ((5.0, 1.69, True), (5.0, 1.70, True),
                                       (5.0, 1.71, False), (1.0, 1.01, False)):
            with self.subTest(limit=limit, actual=actual):
                self.new_router(max_gpu_slowdown_pct=limit)
                self.poll()
                self.record_concurrent(100.0 - actual)
                self.assertAlmostEqual(self.core.gpu_slowdown_pct, actual)
                self.assertGreater(self.core.g_net_tps, 0)
                self.assertEqual(self.core.state, State.COEXIST_FULL if allowed else State.GPU_IDLE_ONLY)
                self.assertEqual("cpu-local" in self.chain(), allowed)
                self.assertEqual(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True), allowed)

    def test_latency_or_zero_net_gain_alone_holds_sidecar_until_gpu_idle(self):
        for cpu_tps, latency in ((10.0, 12.6), (1.0, 10.0)):
            with self.subTest(cpu_tps=cpu_tps, latency=latency):
                self.new_router()
                self.poll()
                self.cpu.ewma_conc_tps = cpu_tps
                self.record_concurrent(99.0, latency)
                self.assertEqual(self.core.state, State.GPU_IDLE_ONLY)
                self.assertFalse(self.core.try_acquire_slot(self.cpu))
                self.gpu.active_requests = 0
                self.gpu.external_busy = True
                self.assertFalse(self.core.try_acquire_slot(self.cpu))
                self.gpu.external_busy = False
                self.assertTrue(self.core.try_acquire_slot(self.cpu))

    def test_reprobe_is_consumed_only_by_successful_reservation(self):
        self.poll()
        self.record_concurrent(98.0)
        self.assertEqual(self.core.state, State.GPU_IDLE_ONLY)
        self.now += self.cfg.reprobe_interval_s - 0.25
        self.assertFalse(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True))
        self.now += 0.25
        for _ in range(2):
            status, health = self.request("GET", "/v1/health")
            self.assertEqual(status, 200)
            self.assertEqual(health["governor"]["local_cpu_allowed_conc"], 1)
            self.assertEqual(self.chain()[0], "cpu-local")
        self.cpu.active_requests = 1
        self.assertFalse(self.core.try_acquire_slot(self.cpu))
        self.cpu.active_requests = 0
        self.assertTrue(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True))
        self.cpu.active_requests = 0
        self.assertNotIn("cpu-local", self.chain())
        self.assertFalse(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True))
        self.now += self.cfg.reprobe_interval_s
        self.assertTrue(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True))

    def test_linux_without_cpu_sensor_is_locked_even_with_plausible_fallback(self):
        self.sensors._os = "linux"
        self.sensors._cpu_inputs = []
        self.poll(50.0)
        self.assert_locked()

    def test_sensor_exception_invalidates_previously_healthy_snapshot(self):
        self.poll()
        self.sensors.read_mem_and_swap.side_effect = OSError("synthetic sensor unavailable")
        self.assertFalse(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True))
        self.assert_locked()
        self.sensors.read_mem_and_swap.side_effect = None
        self.assertFalse(self.core.try_acquire_slot(self.gpu))
        self.assertTrue(self.core.host_hard_lockout)

    def test_forced_slot_cannot_bypass_open_circuit_or_prompt_limit(self):
        self.poll()
        self.cpu.circuit_state = router.CircuitState.OPEN
        self.cpu.circuit_open_until = self.now + 30.0
        self.assertFalse(self.core.try_acquire_slot(self.cpu, force_fresh_eval=True))
        self.assertNotIn("cpu-local", self.chain("cpu"))
        self.cpu.circuit_state = router.CircuitState.CLOSED
        body = {"model": "kettle/sidecar-cpu",
                "messages": [{"role": "user", "content": "word " * 4096}]}
        slots, _, _ = self.core.build_candidate_chain(body, {"X-Kettle-Target": "cpu"})
        self.assertNotIn(self.cpu, slots)

    def test_unregistered_slot_cannot_bypass_thermal_or_capacity_checks(self):
        self.poll()
        self.assertTrue(self.core.try_acquire_slot(self.cpu))
        duplicate = router.BackendSlot("cpu-local", "http://cpu.invalid", "cpu", "test", True, 1, 10)
        with self.subTest(reason="duplicate counter"):
            self.assertFalse(self.core.try_acquire_slot(duplicate, force_fresh_eval=True))
        self.poll(81.0)
        self.assertTrue(self.core.host_hard_lockout)
        alias = router.BackendSlot("alternate", "http://cpu.invalid", "cpu", "test", True, 1, 10)
        with self.subTest(reason="unknown alias during lockout"):
            self.assertFalse(self.core.try_acquire_slot(alias, force_fresh_eval=True))


if __name__ == "__main__":
    unittest.main()
