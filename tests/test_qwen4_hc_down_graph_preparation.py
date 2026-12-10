"""CPU-only provisional Graph policy and exact archived replay target checks."""
import sys,tempfile,unittest,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"tests")]
import build_qwen4_hc_down_graph_candidate as g
import build_qwen4_hc_down_graph_plan as p
from test_gdn_bi_policy import config
from types import SimpleNamespace as NS

class HCGraphPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)/"overlay";g.build(folder)
            cls.policy={}
            exec(compile((folder/g.REL).read_bytes(),g.REL,"exec"),cls.policy)
    def graph_config(self):
        x=config()
        x.additional_config.update(qwen4_sm120_bi=True,qwen4_sm120_bi_long_context=True,qwen4_sm120_bi_hc_down=True,qwen4_sm120_bi_decode_graph=True,gdn_prefill_backend="triton")
        x.model_config.max_model_len=16384
        x.model_config.enforce_eager=False
        x.model_config.hf_text_config.hidden_size=2048
        x.model_config.hf_text_config.hc_count=4
        x.model_config.hf_text_config.hc_lowrank=256
        x.scheduler_config.max_num_seqs=4
        x.scheduler_config.max_num_batched_tokens=258
        x.scheduler_config.max_num_scheduled_tokens=None
        x.scheduler_config.long_prefill_token_threshold=128
        x.scheduler_config.long_prefill_token_threshold_adaptive=False
        x.compilation_config=NS(cudagraph_mode="FULL_DECODE_ONLY",mode=0,prefill_cudagraph_capture_token_sizes=[],decode_cudagraph_capture_request_sizes=[1,2,3,4])
        return x
    def test_policy(self):
        require=self.policy["require_config"]
        self.assertTrue(require(self.graph_config(),True))
        for group,name,value in (
            ("additional_config","qwen4_sm120_bi",False),
            ("additional_config","qwen4_sm120_bi_long_context",False),
            ("additional_config","qwen4_sm120_bi_hc_down",False),
            ("additional_config","qwen4_sm120_bi_decode_graph",False),
            ("scheduler_config","max_num_batched_tokens",256),
            ("scheduler_config","max_num_scheduled_tokens",256),
            ("scheduler_config","max_num_seqs",5),
            ("scheduler_config","long_prefill_token_threshold",129),
            ("scheduler_config","long_prefill_token_threshold_adaptive",True),
            ("model_config","enforce_eager",True),
            ("model_config","max_model_len",16385),
            ("compilation_config","cudagraph_mode","FULL"),
            ("compilation_config","mode",1),
            ("compilation_config","prefill_cudagraph_capture_token_sizes",[128]),
            ("compilation_config","decode_cudagraph_capture_request_sizes",[1,2,4]),
            ("parallel_config","tensor_parallel_size",2),
        ):
            with self.subTest(name=name,value=value):
                x=self.graph_config();obj=getattr(x,group)
                if isinstance(obj,dict):obj[name]=value
                else:setattr(obj,name,value)
                with self.assertRaises(ValueError):require(x,True)
        with self.assertRaises(ValueError):require(self.graph_config(),False)
        x=self.graph_config();x.model_config.enforce_eager=True;x.additional_config["qwen4_sm120_bi_decode_graph"]=False
        self.assertTrue(require(x,True))
        self.assertTrue(require(config(),True))
        x=config();x.additional_config={};self.assertFalse(require(x,False))
    def test_reproducible_policy_only_delta(self):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);a=g.hc.build(r/"eager");b=g.build(r/"graph",r/"delta.patch")
            self.assertEqual(a["dependencies"],b["dependencies"])
            self.assertEqual(set(a["files"]),set(b["files"]))
            self.assertEqual([k for k in a["files"] if a["files"][k]!=b["files"][k]],[g.REL])
            self.assertEqual((r/"delta.patch").read_bytes(),(ROOT/"patches/vllm/0010-qwen4-sm120-hc-down-graph258.patch").read_bytes())
            g.hc.archive(r/"graph",r/"graph.zip")
            self.assertEqual(g.sha((r/"graph.zip").read_bytes()),"cb06699d5a8ab7b953030f69648ccac240b82c9f8471aee9068712fb412cfc84")
    def test_exact_archive_plan_and_expected_coverage(self):
        plan,cov=p.build()
        for name,value,sha in (
            ("qwen4_hc_down_graph258_plan_v1.json",plan,"63254ff23ad307c9e4be7f51049905906e53cc88e8db9f8c5f88f99f7e01124b"),
            ("qwen4_hc_down_graph258_expected_v1.json",cov,"cc6f91c72bdc702e128c9d236d573c99e49ab9c54a9aa4d74c9759d7c9308218"),
        ):
            file=ROOT/"benchmarks/full-model-bi"/name
            self.assertEqual(file.read_bytes(),p.encode(value))
            self.assertEqual(p.sha(file),sha)
        self.assertEqual(cov["expected_replays"],5037)
        self.assertEqual(cov["expected_graph_coverage"],dict(graph_rows=9540,competitive_graph_rows=2863,graph_page_open_rows=16,graph_competitive_boundary_rows=14,max_graph_visible_groups=4095))
        self.assertEqual(len(cov["per_call_replay_sha256"]),583)
    def test_replay_is_decode_only(self):
        steps=[[[0,0,128,128]],[[0,128,128,1],[1,0,129,128]],[[0,129,128,1],[1,128,129,1]],[[0,130,128,1],[1,129,129,1]]]
        self.assertEqual(p.expected_replays(steps),[p.descriptor(3,2)])
if __name__=="__main__":unittest.main()
