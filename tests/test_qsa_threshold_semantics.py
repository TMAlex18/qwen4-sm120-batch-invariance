"""CPU cutoff certificate and deterministic semantic report tests."""
import hashlib,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"prototypes")]
import evaluate_qsa_threshold_semantics as e
import qsa_threshold_reference as r
class ThresholdTests(unittest.TestCase):
    def test_certificate_and_ties(self):
        a=[1.,0.,-0.,1.,-0.,float("nan"),float("inf")]
        self.assertEqual(r.from_cutoff(a,5,0.,3),[0,1,3])
        self.assertEqual(r.from_cutoff(a,5,-0.,3),[0,1,3])
        for wrong in (-1.,1.,2.,float("nan"),float("inf")):
            with self.assertRaises(ValueError):r.from_cutoff(a,5,wrong,3)
    def test_under_budget(self):
        self.assertEqual(r.threshold_select([0.,-1.,float("nan")],2,3),[0,1,-1])
        self.assertEqual(r.threshold_select([float("inf")],0,3),[-1,-1,-1])
        with self.assertRaises(ValueError):r.threshold_select([float("inf")],1,3)
        with self.assertRaises(ValueError):r.threshold_select([1.],2,3)
    def test_frozen_report(self):
        p=ROOT/"benchmarks/qsa-indexer-sm120/qsa_threshold_cpu_semantics_v1.json"
        self.assertEqual(e.encode(e.build()),p.read_bytes())
    def test_gpu_probe_source_compiles_only(self):
        p=ROOT/"prototypes/vllm/v1/qwen4_bi_qsa_threshold_probe.py"
        compile(p.read_bytes(),str(p),"exec")
if __name__=="__main__":unittest.main()
