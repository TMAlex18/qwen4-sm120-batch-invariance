"""CPU checks for scoped HC-down integration; no fabricated GPU evidence."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments"),str(ROOT/"tests")]
import build_qwen4_bi_hc_down_candidate as b
import qwen4_hc_down_regression_v1 as worker
import check_qwen4_hc_down_regression as c
from test_gdn_bi_policy import config
class HcDownIntegrationTests(unittest.TestCase):
    def test_exact_overlay_delta_and_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ref=b.v4.build(root/"v4");m=b.build(root/"hc",root/"delta.patch")
            self.assertEqual(set(m["files"]),set(ref["files"])|{b.HC})
            self.assertEqual({k:v for k,v in m["files"].items() if k not in (b.POLICY,b.HC)}, {k:v for k,v in ref["files"].items() if k!=b.POLICY})
            self.assertEqual((root/"delta.patch").read_bytes(),(ROOT/"patches/vllm/0009-qwen4-sm120-bi-hc-down.patch").read_bytes())
            self.assertEqual(m["files"][b.POLICY]["candidate"],worker.POLICY_SHA)
            self.assertEqual(m["files"][b.HC]["candidate"],worker.HC_SHA)
            self.assertEqual(m["dependencies"],worker.DEPENDENCIES)
            self.assertTrue(callable(c.base_checker(m)))
            b.archive(root/"hc",root/"hc.zip")
            self.assertEqual(b.sha((root/"hc.zip").read_bytes()),"306c286480d3bbe60f7f5e7a56c143dd483edd0f23f0aeba9bc79247687ea85e")
    def policy(self):
        raw=(ROOT/"artifacts/qwen4-hc-down-overlay-v1"/b.POLICY).read_bytes() if (ROOT/"artifacts/qwen4-hc-down-overlay-v1"/b.POLICY).exists() else None
        if raw is None:
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/"overlay";b.build(p);raw=(p/b.POLICY).read_bytes()
        ns={};exec(compile(raw,b.POLICY,"exec"),ns);return ns
    def supported(self):
        x=config()
        x.additional_config.update(qwen4_sm120_bi_long_context=True,qwen4_sm120_bi_hc_down=True,gdn_prefill_backend="triton")
        x.model_config.max_model_len=16384
        x.model_config.hf_text_config.hidden_size=2048
        x.model_config.hf_text_config.hc_count=4
        x.model_config.hf_text_config.hc_lowrank=256
        x.scheduler_config.max_num_seqs=4
        x.scheduler_config.max_num_batched_tokens=258
        x.scheduler_config.long_prefill_token_threshold=128
        x.scheduler_config.long_prefill_token_threshold_adaptive=False
        return x
    def test_fail_closed_scope(self):
        ns=self.policy();require=ns["require_config"];x=self.supported()
        self.assertTrue(require(x,True))
        for group,name,value in (
            ("additional_config","qwen4_sm120_bi",False),
            ("additional_config","qwen4_sm120_bi_long_context",False),
            ("additional_config","qwen4_sm120_bi_decode_graph",True),
            ("scheduler_config","max_num_batched_tokens",256),
            ("scheduler_config","max_num_scheduled_tokens",256),
            ("scheduler_config","max_num_seqs",5),
            ("scheduler_config","long_prefill_token_threshold_adaptive",True),
            ("model_config","enforce_eager",False),
            ("model_config","max_model_len",16385),
            ("parallel_config","tensor_parallel_size",2),
        ):
            with self.subTest(name=name):
                x=self.supported();g=getattr(x,group)
                if isinstance(g,dict):g[name]=value
                else:setattr(g,name,value)
                with self.assertRaises(ValueError):require(x,True)
        with self.assertRaises(ValueError):require(self.supported(),False)
        self.assertTrue(require(config(),True))
        self.assertFalse(ns["hc_down_enabled"](config()))
    def test_worker_transform_and_actual_module_gate(self):
        source=worker.budget.PARENT.read_text(encoding="utf8")
        compile(worker.transform(source),str(worker.SELF),"exec")
        iso=c.load(c.ISOLATED/"report.json");digests={f["name"]:f["weight_sha256"] for f in iso["fixtures"]}
        def record(n,h):return dict(shape=[n,8192],dtype="torch.bfloat16",contiguous=True,padding_nonzero=0,weight_sha256=h)
        modules={f"model.layers.{i}.{t}_hyper_connection.input_mix_weight_down_block_inject":record(272,"a"*64) for i in range(40) for t in ("attn","mlp")}
        modules["model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject"]=record(272,digests["attn0_down"])
        modules["model.layers.37.mlp_hyper_connection.input_mix_weight_down_block_inject"]=record(272,digests["mlp37_down"])
        modules["model.hyper_connection_mixer.input_mix_weight_down"]=record(256,digests["final_down"])
        self.assertEqual(c.modules_check(modules,iso),81)
        modules["model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject"]["padding_nonzero"]=1
        with self.assertRaises(ValueError):c.modules_check(modules,iso)
        r=dict(steps=[[[0,0,2,2]]],trace=dict(hc_down_calls=81,hc_down_merged=80,hc_down_final=1,hc_down_rows=162))
        self.assertEqual(c.route_counts([r])["hc_calls"],81)
        r["trace"]["hc_down_calls"]=0
        with self.assertRaises(ValueError):c.route_counts([r])
if __name__=="__main__":unittest.main()
