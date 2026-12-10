"""CPU tests for the bounded scheduling counterfactual."""
import sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import audit_qwen4_scheduler_budget as a
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=a.build()
        cls.profiles={x["profile"]:x for x in cls.data["profiles"]}
    def test_complete_replay(self):
        self.assertEqual(self.data["observed_traces"],28)
        self.assertEqual(self.data["exact_trace_replay_checks"],56)
        self.assertEqual(len(self.profiles),14)
        for row in self.profiles.values():
            c=row["counterfactual_bi"][0]
            self.assertEqual(c["budget"],256)
            self.assertEqual(c["static"],row["observed"]["bi_eager"])
            self.assertEqual(c["adaptive"],row["observed"]["bi_eager"])
    def test_minimal_budget(self):
        for name,baseline,improved in (("generate_128_b4",66,65),("generate_4096_b4",143,127),("generate_16320_b4",350,319)):
            r=self.profiles[name];c={x["budget"]:x for x in r["counterfactual_bi"]}
            self.assertEqual(c[256]["static"]["total_steps"],baseline)
            self.assertEqual(c[257]["static"]["total_steps"],baseline)
            self.assertEqual(c[258]["static"]["total_steps"],improved)
            self.assertEqual(c[258]["adaptive"]["total_steps"],improved)
    def test_cap_ambiguity_preserved(self):
        r=self.profiles["mixed_128_8193"]
        c=next(x for x in r["counterfactual_bi"] if x["budget"]==258)
        self.assertFalse(c["exact_trace_across_cap_modes"])
        self.assertEqual(c["static"]["total_tokens"],c["adaptive"]["total_tokens"])
    def test_unsupported_geometry(self):
        for lens,g,budget in [([],64,256),([1]*5,64,256),([16384],1,256),([128],64,64)]:
            with self.assertRaises(ValueError):
                a.simulate(lens,g,budget,bi=True,adaptive=False,limit_prefill=lambda p,q,n:n)
if __name__=="__main__":unittest.main()
