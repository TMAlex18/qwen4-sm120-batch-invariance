"""CPU-only contracts for strict recovery and joint metadata coverage."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments")]
import check_qsa_threshold_safe_probe as s
import check_qsa_threshold_joint_probe as c
class StrictJointTests(unittest.TestCase):
    def test_safe_sources(self):
        self.assertEqual(s.sha(ROOT/"prototypes/vllm/v1/qwen4_bi_qsa_threshold_safe.py"),s.w.SAFE_SHA)
        self.assertEqual(s.sha(ROOT/"experiments/qsa_threshold_gpu_smoke_v1.py"),s.w.SMOKE_SHA)
        self.assertEqual(sum(len(a) for _,_,a in s.w.old.cases()),518)
        self.assertEqual(sum(m*s.w.old.REPLAYS for width in s.w.old.GRAPH_WIDTHS for m in s.w.old.GRAPH_ROWS),90)
    def test_joint_transform(self):
        self.assertEqual(c.sha(c.w.PARENT),c.w.PARENT_SHA)
        text=c.w.transform(c.w.PARENT.read_text(encoding="utf8"))
        compile(text,str(c.w.PARENT),"exec")
        self.assertIn("status=safe.strict_select(x,v,y)",text)
        self.assertIn("for lo in range(0,logits.shape[0],258)",text)
        self.assertIn("assert bits(indices,expected)",text)
    def test_joint_workload(self):
        steps=list(c.expected_steps())
        self.assertEqual(len(steps),104)
        self.assertEqual(sum(sum(x["lens"]) for x in steps),45576)
        self.assertEqual(sum(sum(x["lens"]) for x in steps if not x["audit"]),41924)
        self.assertTrue(any(max(x["lens"])>258 for x in steps))
        self.assertTrue(any(x["padded"] for x in steps))
        self.assertTrue(all(max(p+n for p,n in zip(x["prior"],x["lens"]))<=16384 for x in steps))
if __name__=="__main__":unittest.main()
