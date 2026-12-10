"""CPU tests for strict threshold warmed Eager experiment contracts."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"experiments"),str(ROOT/"tools")]
import qwen4_threshold_performance_v1 as w
import check_qwen4_threshold_performance as c

class ThresholdPerformanceTests(unittest.TestCase):
    def test_pinned_transform(self):
        self.assertEqual(w.sha(w.hc.__file__),w.HC_PERF_SHA)
        self.assertEqual(w.sha(w.reg.__file__),w.REG_SHA)
        s=w.transform(w.hc.budget.PARENT.read_text(encoding="utf8"))
        compile(s,"<strict-threshold-warmed-eager>","exec")
        self.assertLess(s.index("from vllm.v1 import qwen4_bi_qsa_threshold_safe as strict"),s.index("assert verify_imports()"))
        self.assertEqual(s.count("strict.strict_select=observed_strict"),1)
        self.assertEqual(s.count("strict.strict_select=original_strict"),1)
        self.assertIn("sample=run(p,audit=repeat==0)",s)
        self.assertIn("sample=run(p)",s)
        self.assertIn("unexpected legacy canonical dispatch",s)
    def test_reference_identity(self):
        self.assertEqual(c.sha(c.REF/"bi_eager.json"),c.REF_SHA)
        self.assertEqual(c.load(c.REF/"journal.json")["run"]["report_sha256"],c.REF_SHA)
        ref=c.load(c.REF/"bi_eager.json")
        params=c.reg.expected_params(ref["params"])
        self.assertEqual(params["additional_config"]["qwen4_sm120_bi_threshold"],True)
        self.assertEqual({k:v for k,v in params.items() if k!="additional_config"},{k:v for k,v in ref["params"].items() if k!="additional_config"})
        self.assertEqual({k:v for k,v in params["additional_config"].items() if k!="qwen4_sm120_bi_threshold"},ref["params"]["additional_config"])
if __name__=="__main__":unittest.main()
