"""CPU-only Graph performance route and source contract tests."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"experiments"),str(ROOT/"tools")]
import qwen4_hc_down_graph_performance_v1 as w
import check_qwen4_hc_down_graph_performance as c
class GraphPerformanceTests(unittest.TestCase):
    def test_transform(self):
        self.assertEqual(w.sha(w.eager.__file__),w.EAGER_SHA)
        self.assertEqual(w.sha(w.graph.__file__),w.GRAPH_REG_SHA)
        s=w.transform(w.eager.budget.PARENT.read_text(encoding="utf8"));compile(s,str(w.SELF),"exec")
        self.assertIn('assert hc_counts==Counter(calls=81*n,merged=80*n,final=n,rows=81*tokens)',s)
        self.assertEqual(s.count("hc_module._qwen4_bi_hc_down_projection=observed_hc_down"),1)
        self.assertEqual(s.count("hc_module._qwen4_bi_hc_down_projection=original_hc_down"),1)
        self.assertIn('sample=run(p,audit=repeat==0)',s)
        self.assertIn('sample=run(p)',s)
    def test_actual_replay_audit(self):
        steps=[[[0,0,128,128]],[[0,128,128,1]],[[0,129,128,1]]]
        row=dict(steps=steps,replays=c.expected_replays(steps),hc_down_route=dict(calls=81,merged=80,final=1,rows=10368))
        self.assertEqual(c.audit(row,{"steps":steps})["replay_steps"],2)
        with self.assertRaises(ValueError):c.audit(dict(row,replays=[]),{"steps":steps})
        with self.assertRaises(ValueError):c.audit(dict(row,hc_down_route=dict(calls=243,merged=240,final=3,rows=10530)),{"steps":steps})
if __name__=="__main__":unittest.main()
