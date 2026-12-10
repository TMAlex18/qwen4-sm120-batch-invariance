"""CPU-only Graph checker coverage. Synthetic rows never archived as GPU observations."""
import sys,unittest,tempfile,json,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"experiments"),str(ROOT/"tools")]
import qwen4_hc_down_graph_regression_v1 as w
import check_qwen4_hc_down_graph_regression as c
class HCGraphTests(unittest.TestCase):
    def test_transform(self):
        self.assertEqual(w.sha(w.PARENT),w.PARENT_SHA)
        self.assertEqual(w.sha(w.eager.__file__),w.EAGER_WORKER_SHA)
        s=w.transform(w.PARENT.read_text(encoding="utf8"));compile(s,str(w.SELF),"exec")
        self.assertIn("assert torch.cuda.is_current_stream_capturing() and capture_event is None",s)
        self.assertIn("CudaGraphManager.capture=old_base_capture",s)
        self.assertTrue(callable(c.base_checker()))
    def test_replay_width_json_contract(self):
        # The V5 base checker returns integer keys. The outer checker must
        # normalize them before its persisted summary is reused by controllers.
        _,cov=c.plan.build()
        widths={int(k):v for k,v in cov["expected_replay_widths"].items()}
        import ast
        tree=ast.parse(Path(c.__file__).read_text(encoding="utf8"))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="validate")
        start=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="widths" for t in n.targets))
        fragment=ast.Module(body=fn.body[start:start+5],type_ignores=[])
        ns=dict(result={"replay_widths":widths},cov=cov,req=c.req)
        exec(compile(fragment,"<width-json-contract>","exec"),ns)
        self.assertEqual(ns["result"]["replay_widths"],cov["expected_replay_widths"])
        self.assertEqual(ns["result"],json.loads(json.dumps(ns["result"])))
        ns=dict(result={"replay_widths":dict(widths,**{})},cov=cov,req=c.req)
        ns["result"]["replay_widths"][1]-=1
        with self.assertRaises(ValueError):exec(compile(fragment,"<width-json-contract>","exec"),ns)
    def test_capture_contract(self):
        modules=c.load(c.EAGER/"report.json")["hc_down_modules"]
        desc=[c.old.descriptor(i) for i in (1,2,3,4)]
        events=[dict(descriptor=d,counts=dict(calls=81,merged=80,final=1,rows=81*d["tokens"]),modules=sorted(modules)) for d in desc]
        d=dict(hc_capture_groups=[dict(retained=desc,events=events)],capture_observations=[desc])
        self.assertEqual(c.capture_check(d,modules),(1,4))
        events[0]["counts"]["calls"]=80
        with self.assertRaises(ValueError):c.capture_check(d,modules)
    def test_complete_base_checker_fixture(self):
        # Test fixture only, derived from actual Eager records. No journal or
        # real capture/replay claim is made. Temporary directory is removed.
        ref=c.load(c.EAGER/"report.json")
        prior=c.old.load_rows(c.EAGER/"report_records.jsonl")
        plan,cov=c.plan.build()
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t);manifest=c.builder.build(folder/"overlay")
            d=dict(ref,overlay=manifest["files"],dependencies=manifest["dependencies"],
                   probe_sha256=c.old.PROBE_SHA,plan_sha256=c.PLAN_SHA,
                   graph_sources=c.old.GRAPH_SOURCES,plan_count=583,completed_calls=583,
                   summary=dict(comparisons=1162,token_exact=1162,output_exact=1162),
                   failed=[],accounting_failures=[],pass_gate=True)
            d["params"]=dict(ref["params"],enforce_eager=False,compilation_config={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4]})
            d["params"]["additional_config"]=dict(ref["params"]["additional_config"],qwen4_sm120_bi_decode_graph=True)
            d["actual_config"]=dict(ref["actual_config"],graph="FULL_DECODE_ONLY",decode_graph_optin=True,compilation_mode=0,prefill_capture_sizes=[],decode_capture_sizes=[1,2,3,4],breakable_graph=False)
            d["captured_graphs"]=[c.old.descriptor(i) for i in (1,2,3,4)]
            d["capture_observations"]=[d["captured_graphs"]]
            d["replay_widths"]=cov["expected_replay_widths"]
            rows=[]
            for call,old in zip(plan["calls"],prior):
                steps=old["steps"];replays=c.plan.expected_replays(steps);ids={r["step"] for r in replays}
                tr=Counter(schedule_calls=len(steps),scheduled_steps=sum(len(s) for s in steps),multi_token_steps=sum(x[3]>1 for s in steps for x in s))
                for i,s in enumerate(steps):
                    if i in ids:continue
                    tokens=sum(x[3] for x in s)
                    mixed=any(p>=q for _,p,q,n in s)
                    tr.update(gdn_calls=30,gdn_candidate=30,fixed_norm_calls=30,indexer_calls=10,indexer_candidate=10,
                              ple_calls=1,ple_candidate=1,qsa_calls=10,qsa_fixed2=10,canonical_calls=10,canonical_rows=10*tokens,
                              competitive_rows=10*sum((p+t+1)//4>512 for _,p,q,n in s for t in range(n)),
                              hc_down_calls=81,hc_down_merged=80,hc_down_final=1,hc_down_rows=81*tokens)
                    tr["gdn_mixed" if mixed else "gdn_prefill"]+=30
                    tr["max_visible_groups"]=max(tr["max_visible_groups"],max((p+n)//4 for _,p,q,n in s))
                row={k:v for k,v in call.items() if k!="expected"}
                row.update(steps=steps,graph_replays=replays,trace=dict(tr),metrics=old["metrics"],outputs=old["outputs"],
                           route_ok=True,no_cache_or_spec=True,one_iteration_verified=True,elapsed=1.0,
                           checks=[dict(name=k,token_exact=True,output_exact=True) for k in call["names"]])
                rows.append(row)
            p=folder/"report.json";r=folder/"records.jsonl";raw=b"".join(c.plan.encode(x) for x in rows);r.write_bytes(raw)
            d.update(records_bytes=len(raw),records_sha256=hashlib.sha256(raw).hexdigest());p.write_bytes(c.plan.encode(d))
            v=c.base_checker()(p,r)
            self.assertTrue(v["gate_pass"]);self.assertEqual(v["graph_replay_steps"],5037);self.assertEqual(v["output_exact"],1162)
            # No synthesized counts can substitute for the actual helper path.
            rows[0]["trace"]["hc_down_calls"]-=1
            raw=b"".join(c.plan.encode(x) for x in rows);r.write_bytes(raw);d.update(records_bytes=len(raw),records_sha256=hashlib.sha256(raw).hexdigest());p.write_bytes(c.plan.encode(d))
            with self.assertRaises(ValueError):c.base_checker()(p,r)
if __name__=="__main__":unittest.main()
