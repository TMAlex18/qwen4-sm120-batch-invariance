"""CPU-only contracts for the scoped two-gate exhaustive diagnostic."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"experiments"),str(ROOT/"tools")]
import qwen4_moe_gate_exhaustive_v1 as w
import check_qwen4_moe_gate_exhaustive as c
class MoEGateExhaustiveTests(unittest.TestCase):
    def test_scope_and_config(self):
        self.assertEqual(len(w.ROWS),258)
        self.assertEqual(len(w.LAYERS)*len(w.KINDS)*len(w.ROWS)*2,3096)
        self.assertEqual(len(w.LAYERS)*len(w.KINDS)*len(w.WIDTHS)*w.REPLAYS,120)
        self.assertEqual(w.REFERENCE["BLOCK_SIZE_K"],w.CANDIDATE["BLOCK_SIZE_K"])
        self.assertEqual(w.REFERENCE["GROUP_SIZE_M"],w.CANDIDATE["GROUP_SIZE_M"])
        self.assertEqual(w.CANDIDATE,dict(BLOCK_SIZE_M=16,BLOCK_SIZE_N=32,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,num_warps=4,num_stages=3))
    def test_layouts(self):
        for m in w.ROWS:
            for name in ("prefix","changed_companions"):
                a=w.indices(m,name)
                self.assertEqual(len(a),m)
                self.assertEqual(len(set(a)),m)
                self.assertTrue(all(0<=i<516 for i in a))
                self.assertTrue(set(range(min(m,2)))<=set(a))
            if m>2:self.assertNotEqual(set(w.indices(m,"prefix")),set(w.indices(m,"changed_companions")))
    def test_checkpoint_and_prior(self):
        self.assertEqual(w.weight_key(0,"router_gate"),"model.language_model.layers.0.mlp.gate.weight")
        self.assertEqual(w.weight_key(39,"shared_expert_gate"),"model.language_model.layers.39.mlp.shared_expert_gate.weight")
        self.assertEqual(w.sha(c.PRIOR/"report.json"),w.PRIOR_REPORT_SHA)
        self.assertEqual(w.sha(c.PRIOR/"validation.json"),w.PRIOR_VALIDATION_SHA)
        old=c.load(c.PRIOR/"validation.json")
        for kind in w.KINDS:
            a=old["summary"][kind]["m16n32"]
            self.assertEqual((a["checks"],a["exact"],a["faster"]),(153,153,27))
            self.assertGreater(a["min_speedup"],2.2)
    def test_negative_comparison(self):
        h="a"*64;k="b"*64
        d=dict(input_sha256=h,reference_sha256=h,candidate_sha256=h,different_elements=0,finite=True)
        self.assertTrue(c.compare(d,256))
        self.assertFalse(c.compare(dict(d,candidate_sha256=k,different_elements=1),256))
        with self.assertRaises(ValueError):c.compare(dict(d,candidate_sha256=k),256)
if __name__=="__main__":unittest.main()
