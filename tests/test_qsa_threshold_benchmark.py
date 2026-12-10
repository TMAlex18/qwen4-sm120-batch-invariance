"""CPU contract tests for observed-shape selector benchmark."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qsa_threshold_benchmark as c
class ThresholdBenchmarkTests(unittest.TestCase):
    def test_frozen_plan(self):
        p=c.plan.build()
        self.assertEqual(c.plan.encode(p),c.PLAN.read_bytes())
        self.assertEqual(c.sha(c.PLAN),c.PLAN_SHA)
        self.assertEqual(len(p["cases"]),39)
        self.assertEqual(sum(x["graph"] for x in p["cases"]),11)
        self.assertEqual(len({(x["rows"],x["width"],x["prefill"]) for x in p["cases"]}),16)
    def test_fixture_visibility(self):
        p=c.plan.build()
        for i,x in enumerate(p["cases"]):
            a,v=c.w.fixture(x,p["seed"]+i)
            self.assertEqual(len(a),x["rows"])
            self.assertTrue(all(len(z)==x["width"] for z in a))
            if x["pattern"]=="under":self.assertTrue(all(n<=512 for n in v))
            if x["pattern"]=="competitive":self.assertTrue(all(n>512 for n in v))
            if x["pattern"]=="mixed":self.assertTrue(any(n<=512 for n in v) and any(n>512 for n in v))
    def test_certificate_and_timing_eligibility(self):
        h="a"*64
        self.assertTrue(c.evidence(dict(exact_rows=2,output_sha256=h,status=[1,1]),2,h,"threshold"))
        self.assertFalse(c.evidence(dict(exact_rows=2,output_sha256=h,status=[1,0]),2,h,"threshold"))
        with self.assertRaises(ValueError):c.evidence(dict(exact_rows=1,output_sha256=h,status=[1,1]),2,h,"threshold")
        t=dict(reference=[2.,3.],threshold=[1.,2.],compact_only=[])
        self.assertEqual(c.timing([["reference","threshold"],["threshold","reference"]],t,["reference","threshold"],2)["reference"],2.5)
        with self.assertRaises(ValueError):c.timing([["reference","threshold"],["threshold","reference"]],dict(t,compact_only=[1.,1.]),["reference","threshold"],2)
if __name__=="__main__":unittest.main()
