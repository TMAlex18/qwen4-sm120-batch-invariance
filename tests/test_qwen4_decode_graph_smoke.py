"""CPU checks for the narrow V5 graph opt-in and replay verifier."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_qwen4_bi_decode_graph_candidate as builder
import check_qwen4_decode_graph_smoke as c
from test_gdn_bi_policy import config
from build_qwen4_decode_graph_smoke_plan import build,encode

class Checks(unittest.TestCase):
    def policy(self):
        s=builder.transform((ROOT/"prototypes/vllm/v1/qwen4_bi.py").read_text(encoding="utf-8"))
        ns={}
        exec(compile(s,"<policy>","exec"),ns)
        return ns["require_config"]
    def graph_config(self):
        q=config();q.model_config.enforce_eager=False;q.model_config.max_model_len=16384
        q.scheduler_config.max_num_seqs=4;q.scheduler_config.long_prefill_token_threshold=128
        q.additional_config.update(qwen4_sm120_bi_long_context=True,qwen4_sm120_bi_decode_graph=True)
        q.compilation_config=NS(mode=0,cudagraph_mode="FULL_DECODE_ONLY",prefill_cudagraph_capture_token_sizes=[],
                               decode_cudagraph_capture_request_sizes=[1,2,3,4])
        return q
    def test_guard(self):
        g=self.policy()
        self.assertTrue(g(config(),True));self.assertTrue(g(self.graph_config(),True))
        q=self.graph_config();q.additional_config.pop("qwen4_sm120_bi_decode_graph")
        with self.assertRaises(ValueError):g(q,True)
        for field,value in (("mode",1),("cudagraph_mode","FULL"),("decode_cudagraph_capture_request_sizes",[1,2,4]),
                            ("prefill_cudagraph_capture_token_sizes",[128])):
            q=self.graph_config();setattr(q.compilation_config,field,value)
            with self.assertRaises(ValueError):g(q,True)
        q=self.graph_config();q.additional_config["qwen4_sm120_bi"]=False
        with self.assertRaises(ValueError):g(q,True)
    def test_overlay(self):
        with TemporaryDirectory() as tmp:
            a=Path(tmp)/"v4";b=Path(tmp)/"v5";patch=Path(tmp)/"patch"
            old=builder.prior.build(a);new=builder.build(b,patch)
            self.assertEqual(set(old["files"]),set(new["files"]))
            self.assertEqual([k for k in old["files"] if old["files"][k]!=new["files"][k]],[builder.REL])
            self.assertEqual(patch.read_bytes(),(ROOT/"patches/vllm/0008-qwen4-decode-only-graph.patch").read_bytes())
    def test_plan(self):
        p=build()
        self.assertEqual(hashlib.sha256(encode(p)).hexdigest(),c.PLAN_SHA)
        self.assertEqual(len(p["calls"]),28);self.assertEqual(sum(len(x["names"]) for x in p["calls"]),62)
    def fixture(self):
        steps=[[[0,0,40,40],[1,0,257,128]],
               [[0,40,40,1],[1,128,257,64]],
               [[0,41,40,1],[1,192,257,65]],
               [[1,257,257,1]]]
        tr=dict(schedule_calls=4,scheduled_steps=7,multi_token_steps=4,gdn_calls=90,gdn_candidate=90,
                fixed_norm_calls=90,gdn_prefill=30,gdn_mixed=60,indexer_calls=30,indexer_candidate=30,
                ple_calls=3,ple_candidate=3,qsa_calls=50,qsa_fixed2=50,canonical_calls=50,
                canonical_rows=2990,max_visible_groups=64)
        return steps,[dict(step=3,**c.descriptor(1))],tr
    def test_replay_accounting(self):
        s,r,t=self.fixture()
        a,p,e,w,z=c.validate_steps(s,r,[(40,3),(257,2)],t)
        self.assertTrue(a);self.assertEqual(p,{"prefill":1,"mixed":2,"decode":1})
        self.assertEqual(e,{"prefill":1,"mixed":2});self.assertEqual(w,{1:1})
        self.assertEqual(z["graph_rows"],1)
    def test_bad_padding(self):
        s,r,t=self.fixture();r[0]["tokens"]=2
        with self.assertRaises(ValueError):c.validate_steps(s,r,[(40,3),(257,2)],t)
    def test_no_graph_fallback(self):
        s,r,t=self.fixture()
        self.assertFalse(c.validate_steps(s,[],[(40,3),(257,2)],t)[0])
    def test_mixed_replay_rejected(self):
        s,r,t=self.fixture();r=[dict(step=1,**c.descriptor(2))]
        with self.assertRaises(ValueError):c.validate_steps(s,r,[(40,3),(257,2)],t)
    def test_bad_trace(self):
        s,r,t=self.fixture();t["canonical_rows"]+=10
        self.assertFalse(c.validate_steps(s,r,[(40,3),(257,2)],t)[0])

if __name__=="__main__":unittest.main()
