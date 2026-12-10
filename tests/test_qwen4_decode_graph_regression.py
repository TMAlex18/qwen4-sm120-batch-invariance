"""CPU-only tests for the full decode-graph regression checker.

The generated replay fixture is synthetic accounting data based on archived
Eager schedules, never a GPU execution result or an archived benchmark.
"""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qwen4_decode_graph_regression as c
from build_qwen4_decode_graph_regression_plan import build,encode,fingerprint

BASE=ROOT/"benchmarks/full-model-bi"

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=build()
        cls.prior=c.load_rows(BASE/"qwen4_full_bi_v4_regression_v1_records.jsonl")
    def test_plan(self):
        self.assertEqual(hashlib.sha256(encode(self.plan)).hexdigest(),c.PLAN_SHA)
        self.assertEqual(len(self.plan["calls"]),583)
        self.assertEqual(sum(len(r["names"]) for r in self.plan["calls"]),1162)
    def test_worker_fingerprint(self):
        p=ROOT/"experiments/qwen4_full_bi_decode_graph_regression_v1.py"
        t=ast.parse(p.read_text(encoding="utf-8"))
        fn=next(n for n in ast.walk(t) if isinstance(n,ast.FunctionDef) and n.name=="fingerprint")
        ns=dict(json=json,hashlib=hashlib)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"<fingerprint>","exec"),ns)
        n=0
        for r,call in zip(self.prior,self.plan["calls"]):
            for o,h in zip(r["outputs"],call["expected"]):
                self.assertEqual(ns["fingerprint"](o),h)
                n+=1
        self.assertEqual(n,1162)
    def test_binary_values(self):
        o=dict(ids=[1],finish="length",top=[{"1":0.0,"2":-1.0}])
        z=dict(ids=[1],finish="length",top=[{"2":-1.0,"1":0.0}])
        self.assertEqual(fingerprint(o),fingerprint(z))
        z["top"][0]["1"]=-0.0
        self.assertNotEqual(fingerprint(o)["output_sha256"],fingerprint(z)["output_sha256"])
    def test_synthetic_complete_checker(self):
        d=c.load(BASE/"qwen4_full_bi_decode_graph_smoke_v1.json")
        d.update(status="completed",probe_sha256=c.PROBE_SHA,plan_sha256=c.PLAN_SHA,plan_count=583,completed_calls=583,
                 completed_by_suite={"long":51,"mixed":18,"frozen":514},summary=dict(comparisons=1162,token_exact=1162,output_exact=1162),
                 accounting_failures=[],failed=[],pass_gate=True)
        prompts=self.plan["prompts"]
        d["prompt_lengths"]={k:len(v) for k,v in prompts.items()}
        d["prompt_sha256"]={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()}
        rows=[];widths=Counter()
        for call,old in zip(self.plan["calls"],self.prior):
            tr=Counter()
            replays=[]
            for i,s in enumerate(old["steps"]):
                tr["schedule_calls"]+=1
                tr["scheduled_steps"]+=len(s)
                tr["multi_token_steps"]+=sum(x[3]>1 for x in s)
                p=any(x[1]<x[2] for x in s)
                q=any(x[1]>=x[2] for x in s)
                if q and not p:
                    replays.append(dict(step=i,**c.descriptor(len(s))))
                    widths[len(s)]+=1
                    continue
                tr["gdn_calls"]+=30;tr["gdn_candidate"]+=30;tr["fixed_norm_calls"]+=30
                tr["gdn_mixed" if q else "gdn_prefill"]+=30
                tr["indexer_calls"]+=10;tr["indexer_candidate"]+=10
                tr["ple_calls"]+=1;tr["ple_candidate"]+=1
                tr["qsa_calls"]+=10;tr["qsa_fixed2"]+=10;tr["canonical_calls"]+=10
                tr["canonical_rows"]+=10*sum(x[3] for x in s)
                tr["competitive_rows"]+=10*sum((x[1]+t+1)//4>512 for x in s for t in range(x[3]))
                tr["max_visible_groups"]=max(tr["max_visible_groups"],max((x[1]+x[3])//4 for x in s))
            r={k:v for k,v in call.items() if k!="expected"}
            r.update(steps=old["steps"],graph_replays=replays,metrics=old["metrics"],trace=dict(tr),route_ok=True,
                no_cache_or_spec=True,one_iteration_verified=True,outputs=old["outputs"],elapsed=1.0,
                checks=[dict(name=k,token_exact=True,output_exact=True) for k in call["names"]])
            rows.append(r)
        d["replay_widths"]={str(k):v for k,v in sorted(widths.items())}
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"r.jsonl";q=Path(td)/"report.json"
            raw=b"".join(encode(r) for r in rows);p.write_bytes(raw)
            d["records_sha256"]=hashlib.sha256(raw).hexdigest();d["records_bytes"]=len(raw);q.write_bytes(encode(d))
            v=c.validate(q,p)
            self.assertTrue(v["gate_pass"])
            self.assertEqual(v["output_exact"],1162)
            self.assertEqual(v["verified_single_iteration_calls"],466)
            self.assertEqual(v["graph_replay_steps"],5037)
            self.assertEqual(v["max_context_requests"],9)
if __name__=="__main__":unittest.main()
