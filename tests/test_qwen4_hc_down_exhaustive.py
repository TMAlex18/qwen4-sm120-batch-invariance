"""CPU checks for exhaustive down tile experiment contracts."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qwen4_hc_down_exhaustive as c
class DownTests(unittest.TestCase):
    def test_all_m(self):
        self.assertEqual(c.plan.ROWS,tuple(range(1,259)))
        for m in c.plan.ROWS:
            a=c.plan.indices(m,"prefix");b=c.plan.indices(m,"changed_companions")
            self.assertEqual(len(a),len(b));self.assertEqual(len(set(b)),m)
            self.assertEqual(set(a)&set(b),set(range(min(m,2))))
            self.assertLess(max(a+b),516)
    def test_fixed_tile(self):
        self.assertEqual(c.plan.CANDIDATE,c.plan.prior.config(16,64,4))
        self.assertEqual(c.plan.CANDIDATE["BLOCK_SIZE_K"],c.plan.REFERENCE["BLOCK_SIZE_K"])
        self.assertEqual(len(c.plan.ROWS)*2*3,1548)
        self.assertEqual(len(c.plan.WIDTHS)*c.plan.REPLAYS*3,60)
    def test_comparison_verdict(self):
        r=dict(input_sha256="c"*64,reference_sha256="a"*64,candidate_sha256="a"*64,different_elements=0,finite=True)
        self.assertTrue(c.compare(r,16))
        self.assertFalse(c.compare(dict(r,candidate_sha256="b"*64,different_elements=1),16))
        with self.assertRaises(ValueError):c.compare(dict(r,different_elements=1),16)
if __name__=="__main__":unittest.main()
