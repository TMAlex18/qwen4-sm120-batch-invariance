"""CPU contracts for real-input shared/router projection isolation."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"experiments"),str(ROOT/"tools")]
import qwen4_moe_projection_probe_v1 as w
import check_qwen4_moe_projection_probe as c
class MoEProjectionTests(unittest.TestCase):
    def test_pinned_transform(self):
        self.assertEqual(w.sha(w.old.SELF),w.PARENT_SHA)
        s=w.transform(w.old.SELF.read_text(encoding="utf8"))
        compile(s,"<moe-shared-projection-isolation-v1>","exec")
        self.assertIn('(UnquantizedLinearMethod,"apply",original_linear,linear)',s)
        self.assertIn('assert inputs==prev["inputs"]',s)
        self.assertIn('assert record==previous["loaded_layers"][layer]',s)
        self.assertIn('projection_probe_schema=1',s)
    def test_actual_sm120_configs(self):
        t=c.configs()
        self.assertEqual(set(t),{(1024,2048),(2048,512)})
        self.assertEqual(c.resolve(t,(1024,2048),1)["BLOCK_SIZE_M"],32)
        self.assertEqual(c.resolve(t,(1024,2048),258)["BLOCK_SIZE_M"],64)
        self.assertEqual(c.resolve(t,(1,2048),258),c.DEFAULT)
        self.assertEqual(c.resolve(t,(256,2048),1),c.DEFAULT)
    def test_preserve_k_and_group(self):
        t=c.configs()
        for shape in w.PROJ_SHAPES.values():
            for m in range(1,259):
                r=c.resolve(t,shape,m)
                self.assertEqual(w.projection_config("reference",r),r)
                for a in w.PROJ_TILES:
                    z=w.projection_config(a,r)
                    self.assertEqual(z["BLOCK_SIZE_K"],r["BLOCK_SIZE_K"])
                    self.assertEqual(z["GROUP_SIZE_M"],r["GROUP_SIZE_M"])
    def test_prior_identity(self):
        self.assertEqual(c.sha(c.PRIOR/"report.json"),w.MOE_REPORT_SHA)
        self.assertEqual(c.sha(c.PRIOR/"validation.json"),c.PRIOR_VAL_SHA)
        d=c.load(c.PRIOR/"validation.json")
        self.assertTrue(d["gate_pass"])
        self.assertEqual(d["fixtures"],27)
        self.assertTrue(all(d["candidate_summary"][k]["median_speedup"]<1 for k in w.old.TILES if k!="reference"))
if __name__=="__main__":unittest.main()
