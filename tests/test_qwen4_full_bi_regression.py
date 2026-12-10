"""CPU tests of frozen+mixed regression coverage and scheduler evidence checking."""
from pathlib import Path
import json
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from check_qwen4_full_bi_regression import plan_for, validate_steps

class RegressionChecks(unittest.TestCase):
    def test_frozen_and_extra_plan(self):
        c=json.loads((ROOT/"benchmarks/baseline/cases.json").read_bytes())
        p,plan=plan_for(c)
        self.assertEqual(len(plan),532)
        frozen=[r for r in plan if r[0]=="frozen"]
        self.assertEqual(len(frozen),514)
        self.assertEqual(sum(len(r[2]) for r in frozen),1021)
        self.assertEqual(sum(r[3]==1 for r in frozen),466)
        self.assertEqual(sum(len(r[2]) for r in plan if r[0]=="mixed" and not r[1].startswith("mixed_ref/")),32)
        self.assertEqual(len(p["mixed_long_961"]),961)
    def fixture(self):
        s=[[[0,0,40,40],[1,0,257,128]],
           [[0,40,40,1],[1,128,257,64]],
           [[0,41,40,1],[1,192,257,65]],
           [[1,257,257,1]]]
        tr=dict(schedule_calls=4,scheduled_steps=7,multi_token_steps=4,gdn_calls=120,
                gdn_prefill=30,gdn_mixed=60,gdn_decode=30,indexer_calls=40,ple_calls=4)
        return s,tr
    def test_mixed_state_progress(self):
        s,tr=self.fixture()
        self.assertEqual(validate_steps(s,[(40,3),(257,2)],tr),dict(prefill=1,mixed=2,decode=1))
    def test_bad_boundary(self):
        s,tr=self.fixture();s[0][1][3]=127
        with self.assertRaises(ValueError):validate_steps(s,[(40,3),(257,2)],tr)
    def test_bad_history(self):
        s,tr=self.fixture();s[1][0][1]=39
        with self.assertRaises(ValueError):validate_steps(s,[(40,3),(257,2)],tr)
    def test_bad_layer_coverage(self):
        s,tr=self.fixture();tr["gdn_mixed"]=0
        with self.assertRaises(ValueError):validate_steps(s,[(40,3),(257,2)],tr)
    def test_bad_final_count(self):
        s,tr=self.fixture()
        with self.assertRaises(ValueError):validate_steps(s,[(40,4),(257,2)],tr)
    def test_single_tail_rejected(self):
        s=[[[0,0,65,64]],[[0,64,65,1]]]
        tr=dict(schedule_calls=2,scheduled_steps=2,multi_token_steps=1,gdn_calls=60,
                gdn_prefill=60,indexer_calls=20,ple_calls=2)
        with self.assertRaises(ValueError):validate_steps(s,[(65,1)],tr)

if __name__=="__main__":unittest.main()
