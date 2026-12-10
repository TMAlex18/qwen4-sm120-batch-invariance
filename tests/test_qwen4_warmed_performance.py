"""CPU-only tests for workload identity, route auditing and statistics."""
import hashlib
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from check_qwen4_warmed_performance import audit,aggregate,build,desc,encode,PLAN_SHA

class PerformanceChecks(unittest.TestCase):
    def test_plan(self):
        p=build()
        self.assertEqual(hashlib.sha256(encode(p)).hexdigest(),PLAN_SHA)
        self.assertEqual(len(p['profiles']),14)
        self.assertEqual(len(p['orders']),5)
        self.assertTrue(all(sorted(x)==list(range(14)) for x in p['orders']))
        self.assertEqual(sum(len(p['prompts'][k]) for v in p['profiles'] for k in v['prompts']),153345)
    def test_graph_replay(self):
        s=dict(steps=[[[0,0,128,128]],[[0,128,128,1]],[[0,129,128,1]]],
               replays=[dict(step=i,**desc(1)) for i in (1,2)])
        self.assertEqual(audit(s,[128],3,'bi_graph')['replay_steps'],2)
        with self.assertRaises(ValueError):audit(s,[128],3,'bi_eager')
    def test_bi_boundary_guard(self):
        s=dict(steps=[[[0,0,129,128]],[[0,128,129,1]]],replays=[])
        self.assertEqual(audit(s,[129],1,'off_eager')['replay_steps'],0)
        with self.assertRaises(ValueError):audit(s,[129],1,'bi_eager')
    def test_statistics(self):
        s=dict(elapsed_seconds=2.,input_tokens=128,output_tokens=3,
               requests=[dict(ttft_seconds=.4,decode_seconds=.6,generated_tokens=3)])
        a=aggregate([s]*5)
        self.assertEqual(a['output_tps']['median'],1.5)
        self.assertEqual(a['ttft_ms']['median'],400)
        self.assertEqual(a['tpot_ms']['median'],300)

if __name__=='__main__':unittest.main()
