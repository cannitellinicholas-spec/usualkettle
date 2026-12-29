import copy
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import kettle_cli as cli
from evaluation import paired, replay, live_guard, sqnr, score_4arm_v2 as score


def receipt(n=16, slots=2):
    def sample(arm, label):
        reqs = [dict(req=str(i), usage_present=True, finish_reason='length',
                     prompt_tokens=80, completion_tokens=50, content_len=80,
                     reasoning_len=0, wall_s=.99) for i in range(slots)]
        dual = arm == 'C'
        return dict(round=label, clean=True, reject_reasons=[], kettle_active=dual,
                    n_gpu_slots=slots, reqs=reqs, all_slots_overlap=True,
                    n_distinct_slot_tid_intervals=slots,
                    slot_tid_keys=[[x, x + 50] for x in range(slots)], submit_skew_ms=4,
                    max_poll_gap_ms=68, shared_wall_s=1.0, agg_tps=50 * slots,
                    total_output_tokens=50 * slots, kettle_busy_samples='20/20' if dual else '0/20',
                    kettle_thr_leaked=False, kettle_drained=True,
                    kettle_stats=[dict(ok=True, predicted_n=100)] if dual else [])

    order = [f'{a}{i}' for i in range(1, n + 1) for a in ('SC' if i % 2 else 'CS')]
    return dict(n_gpu_slots=slots, order=order, warmup=sample('S', 'WARMUP'),
                rounds=[sample(x[0], x) for x in order])


class Timing(unittest.TestCase):
    def test_calibration(self):
        self.assertAlmostEqual(paired.t95(14), 1.7613101358, places=7)
        self.assertAlmostEqual(paired.t95(2), 2.9199855804, places=7)
        self.assertEqual(paired.summarize_dips([1.7] * 16)['verdict'], 'INCONCLUSIVE')
        self.assertEqual(paired.summarize_dips([1, 2.2] * 8)['verdict'], 'INCONCLUSIVE')
        self.assertEqual(paired.summarize_dips([2.0] * 16)['verdict'], 'FAIL')
        self.assertEqual(paired.summarize_dips([-2.66] * 16)['verdict'], 'PASS')
        for bad in (True, '12', math.nan, math.inf, 100):
            self.assertRaises(ValueError, paired.summarize_dips, [bad] * 15)
        for n in (0, 2, 8, 14):
            self.assertEqual(paired.analyze(receipt(n))['timing_verdict'], 'INCONCLUSIVE')

    def test_slots(self):
        for slots in (1, 2, 4):
            rec = receipt(slots=slots)
            rec['promotion_pass'] = True
            m = paired.analyze(rec)
            self.assertEqual(m['timing_verdict'], 'PASS')
            self.assertFalse(m['deployment_verified'])

    def test_mutations(self):
        for key, value in [('n_gpu_slots', 3), ('agg_tps', 1), ('all_slots_overlap', False),
                           ('clean', False), ('kettle_busy_samples', '18/20'), ('kettle_stats', []),
                           ('slot_tid_keys', [[0, 2], [1, 2]]), ('kettle_drained', False),
                           ('max_poll_gap_ms', 251), ('submit_skew_ms', 51)]:
            data = receipt()
            data['rounds'][1][key] = value
            result = paired.analyze(data)
            self.assertEqual(result['timing_verdict'], 'INCONCLUSIVE', key)
            self.assertEqual(len(result['rejected']), 1)
        data = receipt()
        data['rounds'][2]['round'] = 'C1'
        self.assertRaises(ValueError, paired.analyze, data)

    def test_thermal_swap(self):
        p = cli.SystemProfile(os_name='linux', hostname='fixture', ram_avail_gib=16,
                              pkg_temp_c=80, swap_used_mib=1)
        state = {s.name: s.status for s in cli.evaluate_doctor_checks(p, 80)}
        self.assertEqual(state['Thermal Guard'], 'FAIL')
        self.assertEqual(state['RAM & Zero-Swap Guard'], 'FAIL')
        with patch.object(cli, 'read_current_temp_c', return_value=-1):
            self.assertTrue(cli.run_tune_sweep(p).thermal_aborted)

    @patch.object(live_guard, 'HTTPConnection')
    def test_identity_and_slots(self, connection):
        resp = connection.return_value.getresponse.return_value
        resp.status = 200
        models = json.dumps(dict(data=[dict(id='test-model')])).encode()
        idle = [dict(id=i, is_processing=False) for i in range(4)]
        for slots in ([], [idle[0], idle[0]], [dict(id=0)], [dict(id=0, is_processing=True)]):
            resp.read.side_effect = [models, json.dumps(slots).encode()]
            self.assertRaises(ValueError, live_guard.inspect_endpoint, 'http://localhost:1', 'test-model')
        resp.read.side_effect = [models]
        self.assertRaises(ValueError, live_guard.inspect_endpoint, 'http://localhost:1', 'other')
        resp.read.side_effect = [models, json.dumps(idle).encode()]
        self.assertEqual(live_guard.inspect_endpoint('http://localhost:1', 'test-model'), 4)


class Quality(unittest.TestCase):
    def test_scorer(self):
        for answer in ('I reject 432', '432.001', 'the answer is 431 or 432', '-432'):
            self.assertFalse(score.check_task_correctness('p3_math_t0', dict(
                content=answer, finish_reason='stop'))['correct'])
        self.assertFalse(score.score_completion_pair({}, {})['selected_tokens_exact'])
        self.assertFalse(score.score_all({})['complete_matrix'])
        self.assertIsNone(score._extract_top_logprobs({'top_logprobs': [
            dict(id=1, logprob=-0.1), dict(id=2, logprob=-0.1)]}))
        self.assertIsNone(score._extract_top_logprobs({'top_logprobs': [dict(id=True, logprob=-1)]}))

    def test_uk023(self):
        # Archived reconstruction energies for six sampled tensors.
        energies = [
            (32768, 1.354622, .1906496), (32768, 1.211915, .1666529),
            (8192, .3978273, .06451705), (32768, 4.427209, .6237323),
            (8192, .9729768, .1360887), (32768, 7.455451, 1.053455),
        ]
        text = "\n".join(f"SQNR x{i} weights={w} signal={s} noise={n}"
                         for i, (w, s, n) in enumerate(energies))
        summary = sqnr.aggregate(text + "\nAGGREGATE sqnr_db=999")
        self.assertEqual(summary['weights'], 147456)
        self.assertAlmostEqual(summary['sqnr_db'], 8.4991, places=4)
        self.assertRaises(ValueError, sqnr.aggregate, text + "\n" + text)
        self.assertRaises(ValueError, sqnr.aggregate, "AGGREGATE sqnr_db=99")

    def test_uk047(self):
        record = dict(request=dict(temperature=0, top_k=1, seed=42, max_tokens=256,
                                   messages=[{'role': 'user', 'content': 'example'}]),
                      response=dict(choices=[dict(message=dict(reasoning_content='x\u00f2\u00f2'),
                                                   finish_reason='stop')]))
        trial = {side: {name: copy.deepcopy(record) for name in replay.CASES}
                 for side in ('original', 'candidate')}
        self.assertEqual(replay.compare(trial)['tool_calculator']['original']['occurrences'], 2)
        trial['candidate']['coding_merge_intervals']['request']['max_tokens'] = 384
        self.assertRaises(ValueError, replay.compare, trial)
        del trial['candidate']
        self.assertRaises(ValueError, replay.compare, trial)


if __name__ == '__main__':
    unittest.main()
