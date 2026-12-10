import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / 'tools' / 'check_regression.py'
spec = importlib.util.spec_from_file_location('check_regression', MODULE)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

class RegressionCheckerTests(unittest.TestCase):
    def setUp(self):
        self.cases = checker.read_json(checker.BASELINE / 'cases.json')
        self.plan = checker.make_plan(self.cases)
        self.lengths = {c['name']: len(c['ids']) for c in self.cases}

    def rows(self):
        for (label, trial), (names, limit) in self.plan.items():
            n = sum(self.lengths[k] for k in names)
            yield {'condition': label, 'trial': trial, 'names': names, 'limit': limit,
                   'one_iteration_verified': True, 'metrics': {'iterations': 1, 'iteration_tokens': n + len(names), 'vllm:prefix_cache_hits': 0, 'vllm:prefix_cache_queries': n, 'vllm:spec_decode_num_draft_tokens': 0},
                   'outputs': [{'ids': [0], 'top': [{str(i): float(-i) for i in range(20)}]} for _ in names]}

    def validate(self, rows):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'test.jsonl'
            p.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            return checker.validate_round(p, self.cases)

    def test_complete_plan_and_exact_control(self):
        r = self.validate(self.rows()); s = checker.summarize(r)
        self.assertEqual(len(r), 514)
        self.assertEqual(sum(x['n'] for x in s['single_token'].values()), 909)
        self.assertTrue(all(x['n'] == x['exact_top20'] for x in s['single_token'].values()))
        self.assertEqual(s['long_generation_vs_serial']['exact_output'], 112)

    def test_missing_row_rejected(self):
        with self.assertRaises(checker.InvalidRun): self.validate(list(self.rows())[:-1])

    def test_duplicate_rejected(self):
        r = list(self.rows()); r[-1] = r[0]
        with self.assertRaises(checker.InvalidRun): self.validate(r)

    def test_wrong_token_accounting_rejected(self):
        r = list(self.rows()); r[0]['metrics']['iteration_tokens'] += 1
        with self.assertRaises(checker.InvalidRun): self.validate(r)

    def test_cache_hit_rejected(self):
        r = list(self.rows()); r[0]['metrics']['vllm:prefix_cache_hits'] = 1
        with self.assertRaises(checker.InvalidRun): self.validate(r)

    def test_top1_alone_does_not_pass(self):
        r = list(self.rows()); a = next(x for x in r if x['limit'] == 1 and len(x['names']) == 2)
        a['outputs'][0]['top'][0]['1'] = -1.5
        s = checker.summarize(self.validate(r)); bs2 = s['single_token']['2']
        self.assertEqual(bs2['top1'], bs2['n']); self.assertLess(bs2['exact_top20'], bs2['n'])

    def test_exact_values_and_signed_zero(self):
        self.assertTrue(checker.exact_step({'0': -1., '1': -2.}, {'1': -2., '0': -1.}))
        self.assertFalse(checker.exact_step({'0': 0.}, {'0': -0.}))

    def test_nonfinite_rejected(self):
        r = list(self.rows()); r[0]['outputs'][0]['top'][0]['1'] = float('nan')
        with self.assertRaises(checker.InvalidRun): self.validate(r)

if __name__ == '__main__': unittest.main()
