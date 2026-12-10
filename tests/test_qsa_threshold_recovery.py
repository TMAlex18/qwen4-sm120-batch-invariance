"""CPU checks for exact rank-key fallback semantics."""
import sys,unittest,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"prototypes"),str(ROOT/"tools")]
import qsa_threshold_recovery_reference as r
import qsa_threshold_reference as ref
import evaluate_qsa_threshold_semantics as e
class RecoveryTests(unittest.TestCase):
    def test_integer_key_order(self):
        xs=[-e.f32(3.4028234663852886e38),-1.,-e.f32(2**-149),-0.,0.,e.f32(2**-149),1.,e.f32(3.4028234663852886e38)]
        keys=[r.key(x) for x in xs];self.assertEqual(keys,sorted(keys));self.assertEqual(keys[3],keys[4])
        self.assertEqual(len(set(keys)),7)
    def test_recovery_reference(self):
        rng=random.Random(202612106)
        for w in e.WIDTHS:
            for v in sorted({0,1,min(511,w),min(512,w),min(513,w),w}):
                for pattern in e.PATTERNS:
                    a=e.scores_for(pattern,v,rng)+[float("nan")]*(w-v)
                    self.assertEqual(r.recover(a,v),ref.oracle(a,v))
    def test_invalid_and_source(self):
        for a,v in (([1.],2),([float("inf")],1),([1.],-1)):
            with self.assertRaises(ValueError):r.recover(a,v)
        p=ROOT/"prototypes/vllm/v1/qwen4_bi_qsa_threshold_safe.py";compile(p.read_bytes(),str(p),"exec")
if __name__=="__main__":unittest.main()
