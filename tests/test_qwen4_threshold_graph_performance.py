"""CPU-only strict Graph warmed-performance contracts."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments")]
import qwen4_threshold_graph_performance_v1 as w
import check_qwen4_threshold_graph_performance as c
class StrictGraphPerformanceTests(unittest.TestCase):
    def test_transform(self):
        self.assertEqual(w.sha(w.eager.__file__),w.EAGER_SHA)
        self.assertEqual(w.sha(w.graph.__file__),w.GRAPH_REG_SHA)
        s=w.transform(w.eager.hc.budget.PARENT.read_text(encoding="utf8"))
        compile(s,"<strict-threshold-warmed-graph>","exec")
        self.assertIn("tokens=sum(r[-1] for step in eager_steps for r in step)",s)
        self.assertIn('threshold_counts["rows"]==10*tokens',s)
        self.assertIn("sample=run(p,audit=repeat==0)",s)
        self.assertIn("sample=run(p)",s)
        self.assertNotIn("captured_status_buffers",s)
        self.assertEqual(s.count("strict.strict_select=observed_strict"),1)
        self.assertEqual(s.count("strict.strict_select=original_strict"),1)
    def test_reference_and_routes(self):
        self.assertEqual(c.sha(c.HC_GRAPH_REF/"bi_graph.json"),c.HC_GRAPH_SHA)
        self.assertEqual(c.sha(c.HC_GRAPH_REF/"validation.json"),c.HC_GRAPH_VAL_SHA)
        steps=[[[0,0,128,128]],[[0,128,128,1]],[[0,129,128,1]]]
        row=dict(steps=steps,replays=c.expected_replays(steps),
            hc_down_route=dict(calls=81,merged=80,final=1,rows=10368),
            threshold_route=dict(calls=10,rows=1280,fast_rows=1280,recovered_rows=0))
        self.assertEqual(c.audit(row,{"steps":steps})["replay_steps"],2)
        with self.assertRaises(ValueError):c.audit(dict(row,replays=[]),{"steps":steps})
        with self.assertRaises(ValueError):c.audit(dict(row,threshold_route=dict(calls=10,rows=1280,fast_rows=1279,recovered_rows=1)),{"steps":steps})
if __name__=="__main__":unittest.main()
