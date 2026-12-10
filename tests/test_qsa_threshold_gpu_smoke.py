"""CPU-only reconstruction tests for the isolated threshold GPU smoke."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qsa_threshold_gpu_smoke as c
class SmokePlanTests(unittest.TestCase):
    def test_coverage(self):
        cases=list(c.p.cases());self.assertEqual([x[0] for x in cases],list(c.p.WIDTHS))
        self.assertEqual(sum(len(x[2]) for x in cases),518)
        self.assertEqual(sum(m*c.p.REPLAYS for w in c.p.GRAPH_WIDTHS for m in c.p.GRAPH_ROWS),90)
        for w,ds,rows in cases:
            self.assertEqual(len(ds),len(rows))
            for (v,_),a in zip(ds,rows):
                self.assertEqual(len(a),w);self.assertEqual(len(c.p.oracle(a,v)),512)
    def test_graph_inputs_change(self):
        for w in c.p.GRAPH_WIDTHS:
            for m in c.p.GRAPH_ROWS:
                hs={c.p.digest_rows(c.p.graph_case(w,m,r)[1],"f") for r in range(c.p.REPLAYS)}
                self.assertEqual(len(hs),c.p.REPLAYS)
    def test_pinned_sources(self):
        self.assertEqual(c.sha(ROOT/"prototypes/vllm/v1/qwen4_bi_qsa_threshold_probe.py"),c.p.PROBE_SHA)
        self.assertEqual(c.sha(ROOT/"prototypes/vllm/v1/qwen4_bi_qsa_topk.py"),c.p.REF_SHA)
        self.assertEqual(len(c.p.malformed()[0]),8)
if __name__=="__main__":unittest.main()
