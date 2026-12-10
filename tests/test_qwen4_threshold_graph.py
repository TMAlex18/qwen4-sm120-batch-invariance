"""CPU-only strict Graph contract tests. Synthetic counters stay temporary."""
import sys,unittest,tempfile,json,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments"),str(ROOT/"tests")]
import build_qwen4_threshold_graph_candidate as b
import check_qwen4_threshold_graph_regression as c
import qwen4_threshold_graph_regression_v1 as w
import test_qwen4_hc_down_graph_preparation as hp

class StrictGraphTests(unittest.TestCase):
    def test_policy_only(self):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);a=b.eager.build(r/"eager");m=b.build(r/"graph",r/"delta.patch")
            self.assertEqual(set(a["files"]),set(m["files"]))
            self.assertEqual([k for k in a["files"] if a["files"][k]!=m["files"][k]],[b.REL])
            self.assertEqual(a["dependencies"],m["dependencies"])
            self.assertEqual(m["files"][b.REL]["candidate"],w.POLICY_SHA)
            self.assertEqual((r/"delta.patch").read_bytes(),(ROOT/"patches/vllm/0013-qwen4-strict-threshold-decode-graph.patch").read_bytes())
            b.eager.old.hc.archive(r/"graph",r/"graph.zip")
            self.assertEqual(b.sha((r/"graph.zip").read_bytes()),"8a9e15d55a3065a61abbdbc2116547406ecfb5ef5f31a6f31594aff837a837f3")
            ns={};exec(compile((r/"graph"/b.REL).read_bytes(),b.REL,"exec"),ns)
        def config():
            x=hp.HCGraphPreparationTests().graph_config()
            x.additional_config["qwen4_sm120_bi_threshold"]=True
            return x
        self.assertTrue(ns["require_config"](config(),True))
        for key in ("qwen4_sm120_bi","qwen4_sm120_bi_hc_down","qwen4_sm120_bi_long_context","qwen4_sm120_bi_decode_graph"):
            x=config();x.additional_config[key]=False
            with self.assertRaises(ValueError):ns["require_config"](x,True)
        x=config();x.scheduler_config.max_num_batched_tokens=256
        with self.assertRaises(ValueError):ns["require_config"](x,True)
    def test_worker_transform(self):
        self.assertEqual(w.sha(w.hc.__file__),w.HC_GRAPH_SHA)
        self.assertEqual(w.sha(w.strict_reg.__file__),w.STRICT_REG_SHA)
        s=w.transform(w.hc.PARENT.read_text(encoding="utf8"));compile(s,"<strict-threshold-graph-v1>","exec")
        self.assertLess(s.index("from vllm.v1 import qwen4_bi_qsa_threshold_safe as strict"),s.index("assert all(name in sys.modules"))
        self.assertIn('capture_event["_status_tensors"].append(status)',s)
        self.assertIn("st=torch.cat(tensors).cpu().tolist()",s)
        self.assertLess(s.index("result=old_replay(self,desc)"),s.index("st=torch.cat(tensors).cpu().tolist()"))
    def test_capture_counts(self):
        d=c.load(ROOT/"benchmarks/performance-sm120/hc-down-graph-regression-v1/report.json")
        for group in d["hc_capture_groups"]:
            for event in group["events"]:
                event.update(strict_capture_calls=10,strict_capture_rows=10*event["descriptor"]["tokens"])
        self.assertEqual(c.capture_check(d,d["hc_down_modules"]),(1,4))
        d["hc_capture_groups"][-1]["events"][0]["strict_capture_calls"]=9
        with self.assertRaises(ValueError):c.capture_check(d,d["hc_down_modules"])
    def test_full_checker_on_temporary_fixture(self):
        folder=ROOT/"benchmarks/performance-sm120/hc-down-graph-regression-v1"
        d=c.load(folder/"report.json")
        rows=c.old.load_rows(folder/"report_records.jsonl")
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);m=b.build(r/"overlay")
            d["overlay"]=m["files"]
            d["params"]["additional_config"]["qwen4_sm120_bi_threshold"]=True
            for x in rows:
                tr=x["trace"];tr.update(threshold_calls=tr["canonical_calls"],threshold_fast_rows=tr["canonical_rows"],threshold_recovered_rows=0,graph_strict_replay_calls=len(x["graph_replays"]),graph_strict_fast_rows=10*sum(z["tokens"] for z in x["graph_replays"]),graph_strict_recovered_rows=0)
            def save():
                raw=b"".join(c.plan.encode(x) for x in rows)
                (r/"records.jsonl").write_bytes(raw)
                d.update(records_bytes=len(raw),records_sha256=hashlib.sha256(raw).hexdigest())
                (r/"report.json").write_bytes(c.plan.encode(d))
            save();result=c.base_checker()(r/"report.json",r/"records.jsonl")
            self.assertTrue(result["gate_pass"]);self.assertEqual(result["graph_replay_steps"],5037);self.assertEqual(result["output_exact"],1162)
            next(x for x in rows if x["graph_replays"])["trace"]["graph_strict_fast_rows"]-=1
            save()
            with self.assertRaises(ValueError):c.base_checker()(r/"report.json",r/"records.jsonl")
if __name__=="__main__":unittest.main()
