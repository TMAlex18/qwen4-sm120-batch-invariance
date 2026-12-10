"""CPU-only check that the HC benchmark transform preserves timed hook isolation."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"experiments"),str(ROOT/"tools")]
import qwen4_hc_down_performance_v1 as w
import check_qwen4_hc_down_performance as c
class HCPerformanceTests(unittest.TestCase):
    def test_transform(self):
        self.assertEqual(w.sha(w.budget.__file__),w.BUDGET_SHA)
        self.assertEqual(w.sha(w.hc.__file__),w.HC_WORKER_SHA)
        source=w.transform(w.budget.PARENT.read_text(encoding="utf8"));compile(source,str(w.SELF),"exec")
        self.assertEqual(source.count("hc_module._qwen4_bi_hc_down_projection=observed_hc_down"),1)
        self.assertEqual(source.count("hc_module._qwen4_bi_hc_down_projection=original_hc_down"),1)
        self.assertIn('sample=run(p,audit=repeat==0)',source)
        self.assertIn('sample=run(p)',source)
    def test_reference(self):
        self.assertEqual(c.sha(c.REF/"bi_eager.json"),c.REF_SHA)
        ref=c.load(c.REF/"bi_eager.json")
        self.assertEqual(len(c.budget.expected_outputs(ref)),23)
        self.assertEqual(c.reg.expected_params(ref["params"])["additional_config"]["qwen4_sm120_bi_hc_down"],True)
if __name__=="__main__":unittest.main()
