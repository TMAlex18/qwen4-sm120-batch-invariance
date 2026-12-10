"""CPU contracts for warmed narrow gate Eager measurement."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments")]
import qwen4_moe_gate_performance_v1 as w
import check_qwen4_moe_gate_performance as c
class MoeGatePerformanceTests(unittest.TestCase):
    def test_transform_and_hooks(self):
        self.assertEqual(w.sha(w.prior.SELF),w.PRIOR_SHA)
        self.assertEqual(w.sha(w.reg.SELF),w.REG_SHA)
        s=w.transform(w.prior.hc.budget.PARENT.read_text(encoding="utf8"))
        compile(s,"<moe-gate-warmed-eager-v1>","exec")
        self.assertIn("qwen4_sm120_bi_moe_gate=True",s)
        self.assertIn('gate_counts[k+"_calls"]==40*len(steps)',s)
        self.assertIn("sample=run(p,audit=repeat==0)",s)
        self.assertIn("sample=run(p)",s)
        self.assertEqual(s.count("gate_linear._qwen4_bi_moe_gate_projection=observed_gate"),1)
        self.assertEqual(s.count("gate_linear._qwen4_bi_moe_gate_projection=original_gate"),1)
        self.assertEqual(s.count("FusedMoERouter.select_experts=observed_route"),1)
        self.assertEqual(s.count("FusedMoERouter.select_experts=original_route"),1)
        self.assertNotIn("gate_bi.linear_batch_invariant",s)
        self.assertNotIn("self._compute_routing",s)
    def test_reference_delta(self):
        self.assertEqual(c.sha(c.REF/"bi_eager.json"),c.REF_SHA)
        ref=c.load(c.REF/"bi_eager.json")
        p=c.reg.expected_params(ref["params"])
        self.assertEqual(p.pop("additional_config").pop("qwen4_sm120_bi_moe_gate"),True)
        self.assertEqual(p,{k:v for k,v in ref["params"].items() if k!="additional_config"})
if __name__=="__main__":unittest.main()
