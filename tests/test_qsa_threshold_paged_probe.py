"""CPU-only contracts for the actual paged score threshold integration."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments")]
import qsa_threshold_paged_probe_v1 as w
import check_qsa_threshold_paged_probe as c
class PagedThresholdTests(unittest.TestCase):
    def test_transform(self):
        self.assertEqual(w.sha(w.PARENT),w.PARENT_SHA)
        s=w.transform(w.PARENT.read_text(encoding="utf8"));compile(s,str(w.PARENT),"exec")
        self.assertIn('status=threshold.threshold_probe(logits,visible,indices)',s)
        self.assertIn('ops._topk=observed if capture else reference_topk',s)
        self.assertIn('assert bool(eq.all()) and status_list==[1]*len(vis)',s)
    def test_actual_run_plan(self):
        rows=list(c.expected_runs())
        self.assertEqual(len(rows),104)
        self.assertEqual(sum(not row[-1] for row in rows),8)
        self.assertEqual(len({(n,m,cond,tuple(order),active) for n,order,m,cond,active in rows}),104)
        self.assertEqual(c.sha(c.REF),c.REF_SHA)
if __name__=="__main__":unittest.main()
