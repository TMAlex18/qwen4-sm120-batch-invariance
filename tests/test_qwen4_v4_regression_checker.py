"""CPU checks of the frozen workload and V4 regression verifier."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qwen4_full_bi_v4_regression as c
from build_qwen4_v4_regression_plan import build,encode

class V4RegressionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=build(json.loads((ROOT/"benchmarks/baseline/cases.json").read_bytes()))

    def test_plan_digest_and_coverage(self):
        p=self.plan
        self.assertEqual(hashlib.sha256(encode(p)).hexdigest(),c.PLAN_SHA)
        self.assertEqual(Counter(r["suite"] for r in p["calls"]),{"long":51,"mixed":18,"frozen":514})
        self.assertEqual(sum(len(r["names"]) for r in p["calls"] if r["suite"]=="long" and not r["reference"]),88)
        self.assertEqual(sum(len(p["prompts"][k]) for r in p["calls"] if r["suite"]=="long" for k in r["names"]),316920)
        self.assertEqual(sum(r["reference"] for r in p["calls"]),15)
        self.assertEqual(max(len(p["prompts"][k])+r["limit"] for r in p["calls"] for k in r["names"]),16384)

    def test_frozen_order_and_prompts(self):
        prior=c.rows(ROOT/"benchmarks/full-model-bi/qwen4_full_bi_regression_v2_records.jsonl")
        wanted=[r for r in self.plan["calls"] if r["suite"]!="long"]
        self.assertEqual([c.identity(r) for r in prior],[c.identity(r) for r in wanted])
        old=c.load(ROOT/"benchmarks/full-model-bi/qwen4_full_bi_regression_v2.json")
        for k,digest in old["prompt_sha256"].items():
            self.assertEqual(hashlib.sha256(json.dumps(self.plan["prompts"][k],separators=(",",":")).encode()).hexdigest(),digest)

    def fixture(self):
        steps=[[[0,0,40,40],[1,0,257,128]],
               [[0,40,40,1],[1,128,257,64]],
               [[0,41,40,1],[1,192,257,65]],
               [[1,257,257,1]]]
        tr=dict(schedule_calls=4,scheduled_steps=7,multi_token_steps=4,gdn_calls=120,
                gdn_candidate=120,fixed_norm_calls=120,gdn_prefill=30,gdn_mixed=60,gdn_decode=30,
                indexer_calls=40,indexer_candidate=40,ple_calls=4,ple_candidate=4,
                qsa_calls=60,qsa_fixed2=60,canonical_calls=60,canonical_rows=3000,
                max_visible_groups=64)
        return steps,tr

    def test_mixed_accounting(self):
        s,t=self.fixture()
        self.assertEqual(c.validate_steps(s,[(40,3),(257,2)],t),(True,{"prefill":1,"mixed":2,"decode":1},0,64,300))

    def test_bad_canonical_rows(self):
        s,t=self.fixture();t["canonical_rows"]-=1
        self.assertFalse(c.validate_steps(s,[(40,3),(257,2)],t)[0])

    def test_bad_chunk(self):
        s,t=self.fixture();s[0][1][3]=127
        with self.assertRaises(ValueError):c.validate_steps(s,[(40,3),(257,2)],t)

    def test_bad_final_state(self):
        s,t=self.fixture()
        with self.assertRaises(ValueError):c.validate_steps(s,[(40,4),(257,2)],t)

    def test_context_boundary(self):
        p=16320;n=64;steps=[[[0,j,p,128]] for j in range(0,p-64,128)]
        prior=sum(s[0][3] for s in steps)
        if prior<p:steps.append([[0,prior,p,p-prior]])
        pre=len(steps)
        steps.extend([[[0,p+j,p,1]] for j in range(n-1)])
        count=len(steps);tokens=p+n-1
        comp=max(0,tokens-2051)
        tr=dict(schedule_calls=count,scheduled_steps=count,multi_token_steps=pre,gdn_calls=30*count,
                gdn_candidate=30*count,fixed_norm_calls=30*count,gdn_prefill=30*pre,gdn_decode=30*(n-1),
                indexer_calls=10*count,indexer_candidate=10*count,ple_calls=count,ple_candidate=count,
                qsa_calls=10*count,qsa_fixed2=10*count,canonical_calls=10*count,
                canonical_rows=tokens*10,competitive_rows=comp*10,max_visible_groups=4095)
        self.assertEqual(c.validate_steps(steps,[(p,n)],tr),(True,{"prefill":pre,"decode":n-1},comp,4095,tokens))

if __name__=="__main__":unittest.main()
