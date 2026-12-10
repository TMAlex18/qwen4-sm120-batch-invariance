"""CPU-only gate overlay contracts; temporary fixtures are not GPU evidence."""
import sys,unittest,tempfile,json,subprocess,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments"),str(ROOT/"tests")]
import build_qwen4_moe_gate_candidate as b
import qwen4_moe_gate_regression_v1 as w
import check_qwen4_moe_gate_regression as c
import test_qwen4_hc_down_candidate as hc_tests
class MoeGateCandidateTests(unittest.TestCase):
    def config(self):
        x=hc_tests.HcDownIntegrationTests().supported()
        x.additional_config.update(qwen4_sm120_bi_threshold=True,qwen4_sm120_bi_moe_gate=True)
        t=x.model_config.hf_text_config
        t.num_experts=256;t.num_experts_per_tok=8;t.moe_intermediate_size=512;t.shared_expert_intermediate_size=512;t.hidden_act="silu"
        return x
    def test_overlay_delta(self):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);old=b.eager.build(r/"old");new=b.build(r/"new",r/"delta.patch")
            self.assertEqual(set(new["files"]),set(old["files"])|{b.MODEL,b.LINEAR})
            self.assertEqual([k for k in old["files"] if old["files"][k]!=new["files"][k]],[b.POLICY])
            self.assertEqual(new["dependencies"],w.DEPENDENCIES)
            self.assertEqual({k:new["files"][k]["candidate"] for k in (b.POLICY,b.MODEL,b.LINEAR)},
                {b.POLICY:w.POLICY_SHA,b.MODEL:w.MODEL_SHA,b.LINEAR:w.LINEAR_SHA})
            self.assertEqual((r/"delta.patch").read_bytes(),(ROOT/"patches/vllm/0014-qwen4-sm120-moe-gates.patch").read_bytes())
            b.eager.old.hc.archive(r/"new",r/"new.zip")
            self.assertEqual(b.sha((r/"new.zip").read_bytes()),"1240de138f4aa8378979b7908e4bc867092d96a2d446952f440ea9e7475a0d64")
            for rel in (b.MODEL,b.LINEAR):
                p=r/"old"/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((b.eager.old.hc.v4.BASE/rel).read_bytes())
            subprocess.run(["git","-c","core.autocrlf=false","apply","--whitespace=error-all",str(r/"delta.patch")],cwd=r/"old",check=True)
            for rel in (b.POLICY,b.MODEL,b.LINEAR):self.assertEqual((r/"old"/rel).read_bytes(),(r/"new"/rel).read_bytes())
            ns={};exec(compile((r/"new"/b.POLICY).read_bytes(),b.POLICY,"exec"),ns)
            self.assertTrue(ns["require_config"](self.config(),True))
            for flag in ("qwen4_sm120_bi","qwen4_sm120_bi_hc_down","qwen4_sm120_bi_threshold","qwen4_sm120_bi_long_context"):
                x=self.config();x.additional_config[flag]=False
                with self.assertRaises(ValueError):ns["require_config"](x,True)
            for k,v in (("num_experts",128),("num_experts_per_tok",4),("shared_expert_intermediate_size",256),("moe_intermediate_size",1024),("hidden_act","relu")):
                x=self.config();setattr(x.model_config.hf_text_config,k,v)
                with self.assertRaises(ValueError):ns["require_config"](x,True)
            for k in ("enable_expert_parallel","enable_eplb","use_ubatching"):
                x=self.config();setattr(x.parallel_config,k,True)
                with self.assertRaises(ValueError):ns["require_config"](x,True)
            x=self.config();x.additional_config[b.FLAG]=False
            self.assertTrue(ns["require_config"](x,True))
            self.assertFalse(ns["moe_gate_enabled"](x))
            self.assertTrue(callable(c.base_checker(new)))
    def test_runner(self):
        self.assertEqual(w.sha(w.prior.SELF),w.PRIOR_SHA)
        s=w.transform(w.prior.hc.budget.PARENT.read_text(encoding="utf8"))
        compile(s,"<moe-gate-eager-regression-v1>","exec")
        self.assertLess(s.index("from vllm.model_executor.layers import linear as gate_linear"),s.index("assert all(name in sys.modules"))
        self.assertIn("gate_bi.linear_batch_invariant(x,layer.weight)",s)
        self.assertIn("self._compute_routing(hidden_states,router_logits,topk_indices_dtype,input_ids=input_ids)",s)
        self.assertIn('r.get("route_exact")==40*n',s)
    def test_route_counts(self):
        trace={k:40 for k in ("router_gate_calls","router_gate_exact","shared_gate_calls","shared_gate_exact","route_exact")}
        trace.update({k:80 for k in ("router_gate_rows","shared_gate_rows","route_rows")})
        r=dict(steps=[[[0,0,2,2]]],trace=trace)
        self.assertEqual(c.gate_routes([r])["route_exact"],40)
        trace["route_exact"]=39
        with self.assertRaises(ValueError):c.gate_routes([r])
    def test_gate_identities(self):
        old=c.load(c.PROJ/"report.json")["loaded_layers"];m={}
        for l in range(40):
            for kind,n,suffix in (("router_gate",256,"gate"),("shared_gate",1,"shared_expert_gate")):
                h=old[str(l)]["weights"]["router_gate" if n==256 else "shared_expert_gate"]["sha256"] if str(l) in old else "a"*64
                m[f"language_model.model.layers.{l}.mlp.{suffix}"]=dict(kind=kind,shape=[n,2048],dtype="torch.bfloat16",contiguous=True,
                    layer_class="GateLinear" if n==256 else "ReplicatedLinear",weight_sha256=h)
        self.assertEqual(c.modules_check(m),80)
        bad=copy.deepcopy(m);bad["language_model.model.layers.19.mlp.gate"]["weight_sha256"]="b"*64
        with self.assertRaises(ValueError):c.modules_check(bad)
    def test_frozen_base_validator_temporary_report(self):
        # Only validate compatibility of the unchanged historical base checker.
        # No fabricated report enters artifacts or the full acceptance checker.
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);manifest=b.build(r/"overlay")
            d=c.load(c.REF/"report.json")
            d["params"]=c.expected_params(d["params"]);d["overlay"]=manifest["files"];d["dependencies"]=manifest["dependencies"]
            p=r/"temporary-checker-fixture.json";p.write_text(json.dumps(d),encoding="utf8")
            result=c.base_checker(manifest)(p,c.REF/"report_records.jsonl")
            self.assertTrue(result["gate_pass"])
if __name__=="__main__":unittest.main()
