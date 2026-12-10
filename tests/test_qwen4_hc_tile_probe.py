"""CPU-only shape, schedule, and fixed-reduction probe contracts."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qwen4_hc_tile_probe as c
class HCTileTests(unittest.TestCase):
    def test_layouts(self):
        for m in c.plan.ROWS:
            a=c.plan.layout_indices(m,"prefix");b=c.plan.layout_indices(m,"changed_companions")
            self.assertEqual(len(set(a)),m);self.assertEqual(len(set(b)),m)
            self.assertEqual(set(a)&set(b),set(range(min(m,2))))
            self.assertLess(max(a+b),2*max(c.plan.ROWS))
        with self.assertRaises(ValueError):c.plan.layout_indices(0,"prefix")
    def test_fixture_geometry(self):
        a=c.plan.expected_fixtures()
        self.assertEqual(len(a),6)
        self.assertEqual([(n,k) for _,n,k in a],[(272,8192),(8192,256),(272,8192),(8192,256),(256,8192),(8192,256)])
    def test_fixed_k(self):
        self.assertEqual(len(c.plan.CONFIGS),7)
        self.assertEqual({v["BLOCK_SIZE_K"] for v in c.plan.CONFIGS.values()},{64})
        self.assertEqual(c.plan.CONFIGS["reference"],c.plan.config(128,128,8))
        self.assertEqual(len(c.plan.ROWS)*len(c.plan.CONFIGS)*len(c.plan.expected_fixtures())*2,1092)
if __name__=="__main__":unittest.main()
