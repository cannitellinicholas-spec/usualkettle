"""Independent synthetic traces for the offline checkpoint cost model."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch


spec = spec_from_file_location("prefix_replay", Path(__file__).resolve().parents[1] /
                               "tools" / "kettle_prefix_replay.py")
tool = module_from_spec(spec)
spec.loader.exec_module(tool)


def turn(tokens, scope=1, **fields):
    return dict(scope=scope, tokens=tokens, **fields)


def simulate(rows, *flags):
    data = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    return tool.replay(io.BytesIO(data), tool.options(["--per-turn", *flags]))


POLICIES = ("fifo_thinned", "lcp_thinned")


class PrefixReplayTest(unittest.TestCase):
    def test_exact_live_tip_and_generated_suffix(self):
        rows = [turn([1, 2], generated=[3]), turn([1, 2, 3, 4]), turn([1, 2, 5])]
        result = simulate(rows)
        self.assertEqual(result["prompt_tokens"], 9)
        for key in POLICIES:
            counts = result[key]
            self.assertEqual(counts["prefill_by_turn"], [2, 1, 1])
            self.assertEqual(counts["tip_hits"], 1)
            self.assertEqual(counts["checkpoint_hits"], 1)
            self.assertEqual(counts["restored_bytes"], 65863680 + 2 * 5760)

    def test_a_common_prefix_alone_cannot_rewind_recurrent_state(self):
        for key in POLICIES:
            for cuts, cost in [([], 4), ([2], 2)]:
                rows = [turn([1, 2, 3, 4], cuts=cuts), turn([1, 2, 9, 4])]
                self.assertEqual(simulate(rows)[key]["prefill_by_turn"], [4, cost])

    def test_isolation_and_reset(self):
        rows = [turn([1, 2]), turn([1, 2], scope=2), {"reset": 1},
                turn([1, 2]), turn([1, 2, 3], scope=2), {"reset": 2}, turn([1, 2, 3], scope=2)]
        for key in POLICIES:
            self.assertEqual(simulate(rows)[key]["prefill_by_turn"], [2, 2, 2, 1, 3])

    def test_partial_needs_intact_live_kv(self):
        rows = [turn([1, 2, 3], cuts=[2]), turn([1, 2, 4]), turn([7]), turn([1, 2, 3])]
        for key in POLICIES:
            self.assertEqual(simulate(rows)[key]["prefill_by_turn"], [3, 1, 1, 0])
            partial = simulate(rows, "--partial")[key]
            self.assertEqual(partial["prefill_by_turn"], [3, 1, 1, 3])
            self.assertEqual(partial["restored_bytes"], 65863680)

    def test_thinning_respects_current_turn_oldest_recent_and_siblings(self):
        # At length 9 and step 4, 5 is recent, 4,3,2 are redundant, 1 is oldest.
        rows = [turn([1] * 5, cuts=[1, 2, 3, 4]), turn([8, 8]),
                turn([1] * 9), turn([8, 8, 8])]
        for key in POLICIES:
            self.assertEqual(simulate(rows[:1], "--min-step", "4")[key]["thinned"], 0)
            counts = simulate(rows, "--min-step", "4")[key]
            self.assertEqual(counts["thinned"], 3)
            self.assertEqual(counts["prefill_by_turn"], [5, 2, 4, 1])
            self.assertEqual(simulate(rows, "--min-step", "0")[key]["thinned"], 0)

    def test_lcp_keeps_fork_but_can_lose_to_fifo(self):
        # Pool holds a 4-token anchor and a leaf worth just one extra token.
        # The third checkpoint displaces the anchor under FIFO, the leaf under LCP.
        start = [turn([1, 2, 3, 4, 5], cuts=[4]), turn([8])]
        for last, delta in [([1, 2, 3, 4, 6], 4), ([1, 2, 3, 4, 5], -1)]:
            result = simulate(start + [turn(last)], "--max-checkpoints", "2", "--prefill-tps", "2")
            self.assertEqual(result["fifo_minus_lcp_tokens"], delta)
            self.assertEqual(result["projected_fifo_minus_lcp_seconds"], delta / 2)
            for key in POLICIES:
                self.assertGreater(result[key]["evicted"], 0)
                self.assertEqual(result[key]["projected_prefill_seconds"],
                                 sum(result[key]["prefill_by_turn"]) / 2)

    def test_partial_cannot_cross_scopes_even_with_equal_tokens(self):
        rows = [turn([1, 2]), turn([1, 2], scope=2), turn([1, 2])]
        for key in POLICIES:
            self.assertEqual(simulate(rows, "--partial")[key]["prefill_by_turn"], [2, 2, 2])

    def test_no_pool_still_reuses_the_tip_and_bypass_charges_aux(self):
        rows = [turn([1, 2]), turn([1, 2, 3], aux=True), turn([1, 2, 4])]
        for key in POLICIES:
            for switch in ("--cache-mib", "--max-checkpoints"):
                counts = simulate(rows, switch, "0")[key]
                self.assertEqual(counts["peak_checkpoint_bytes"], 0)
                self.assertEqual(counts["prefill_by_turn"], [2, 1, 3])
                bypass = simulate(rows, switch, "0", "--bypass-aux")[key]
                self.assertEqual(bypass["prefill_by_turn"], [2, 3, 1])

    def test_mtp_and_key_precision_have_separate_costs(self):
        rows = [turn([1] * 32768), turn([2] * 32768)]
        for flags, mib, evicted in [((), 242.8125, 0), (("--mtp",), 260.8125, 1),
                                    (("--mtp", "--k-type", "q8_0"), 348.8125, 1)]:
            result = simulate(rows, *flags)
            for key in POLICIES:
                counts = result[key]
                self.assertEqual(counts["written_bytes"], int(mib * 2 * (1 << 20)))
                self.assertEqual(counts["evicted"], evicted)
                self.assertLessEqual(counts["peak_checkpoint_bytes"], 512 << 20)

    def test_thinning_defaults_keep_oldest_and_respect_spacing(self):
        # New end 20000, so 11808 is recent and 3616 is exactly one step older.
        rows = [turn([1] * 11808, cuts=[10, 11, 3616, 3617]), turn([1] * 20000)]
        result = simulate(rows)
        self.assertEqual(result["assumptions"]["max_checkpoints"], 32)
        self.assertEqual(result["assumptions"]["min_step"], 8192)
        for key in POLICIES:
            self.assertEqual(result[key]["thinned"], 2)
            self.assertEqual(result[key]["prefill_by_turn"], [11808, 8192])

    def test_trace_bounds_and_opaque_identifiers(self):
        self.assertRaises(ValueError, simulate, [turn([0] * 131072, generated=[1])])
        self.assertRaises(ValueError, simulate, [turn([0] * 260, cuts=list(range(1, 258)))])
        self.assertRaises(ValueError, simulate, [turn([1 << 31])])
        with patch.object(tool, "MAX_LINE", 16):
            self.assertRaises(ValueError, simulate, [turn([1, 2])])

    def test_oversize_checkpoint_does_not_evict_fitting_entry(self):
        rows = [turn([4]), turn([3] * 100), turn([4])]
        for key in POLICIES:
            counts = simulate(rows, "--cache-mib", "63")[key]
            self.assertEqual(counts["prefill_by_turn"], [1, 100, 0])
            self.assertEqual(counts["oversize"], 1)
            self.assertEqual(counts["evicted"], 0)

    def cli(self, data, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr), patch.object(
                tool.sys, "stdin", io.TextIOWrapper(io.BytesIO(data))):
            try:
                status = tool.main(list(argv))
            except SystemExit as error:
                status = error.code
        self.assertNotIn("PRIVATE", stdout.getvalue() + stderr.getvalue())
        self.assertNotIn("987654321", stdout.getvalue() + stderr.getvalue())
        return status, stdout.getvalue(), stderr.getvalue()

    def test_cli_outputs_only_aggregate_counts_by_default(self):
        line = b'{"scope":987654321,"tokens":[987654321]}\n'
        status, out, err = self.cli(line + line)
        self.assertEqual((status, err), (0, ""))
        report = json.loads(out)
        self.assertEqual(report["turns"], 2)
        self.assertNotIn("trace", report["assumptions"])
        self.assertNotIn("projected_fifo_minus_lcp_seconds", report)
        for key in POLICIES:
            self.assertNotIn("prefill_by_turn", report[key])
            self.assertEqual(report[key]["prefill_tokens"], 1)

    def test_cli_rejects_invalid_trace_without_echo_or_partial_output(self):
        for bad in [b"", b"\xff", b'{"reset":1}', b'{"scope":1,"scope":2,"tokens":[1]}',
                    b'{"scope":1,"tokens":[1],"prompt":"PRIVATE"}', b'{"tokens":[1]}',
                    b'{"scope":true,"tokens":[1]}', b'{"scope":1,"tokens":[false]}',
                    b'{"scope":1,"tokens":[-2]}', b'{"scope":1,"tokens":[1.0]}',
                    b'{"scope":1,"tokens":[]}', b'{"scope":1,"tokens":[1],"cuts":[1]}',
                    b'{"scope":1,"tokens":[1,2,3],"cuts":[2,1]}',
                    b'{"scope":1,"tokens":[1,2,3],"cuts":[2,2]}',
                    b'{"scope":1,"tokens":[1],"generated":null}', b"[]", b"PRIVATE"]:
            with self.subTest(bad=bad):
                status, out, err = self.cli(bad)
                self.assertEqual((status, out), (2, ""))
                self.assertTrue(err)
        self.assertEqual(self.cli(b'{"scope":1,"tokens":[1]}\nPRIVATE')[:2], (2, ""))

    def test_cli_invalid_options_and_missing_file_are_redacted(self):
        for args in [("--prefill-tps", "nan"), ("--prefill-tps", "0"), ("--min-step", "-1"),
                     ("--cache-mib", "PRIVATE"), ("--PRIVATE",), ("PRIVATE/missing",)]:
            self.assertEqual(self.cli(b"", *args)[:2], (2, ""))


if __name__ == "__main__":
    unittest.main()
