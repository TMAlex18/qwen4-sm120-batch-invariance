"""CPU-only checks for the experimental policy and reproducible source overlay."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
policy=load("qwen4_bi_policy",ROOT/"prototypes/vllm/v1/qwen4_bi.py")
builder=load("build_gdn_bi_candidate",ROOT/"tools/build_gdn_bi_candidate.py")

def config():
    text=type("Qwen4ExpTextConfig",(),{})()
    vars(text).update(linear_num_key_heads=16,linear_num_value_heads=32,
        linear_key_head_dim=128,linear_value_head_dim=128,linear_conv_kernel_dim=4)
    return NS(additional_config={"qwen4_sm120_bi":True},model_config=NS(
        hf_text_config=text,dtype="torch.bfloat16",enforce_eager=True,runner_type="generate",is_encoder_decoder=False),
        cache_config=NS(cache_dtype="auto",enable_prefix_caching=False,use_replayssm=False,use_kda_recoverssm=False),
        scheduler_config=NS(async_scheduling=False,max_num_batched_tokens=256,max_num_scheduled_tokens=None,
            long_prefill_token_threshold=0),
        parallel_config=NS(tensor_parallel_size=1,pipeline_parallel_size=1,data_parallel_size=1,
            prefill_context_parallel_size=1,decode_context_parallel_size=1),
        quant_config=None,speculative_config=None,kv_transfer_config=None,ec_transfer_config=None,lora_config=None)

class PolicyTests(unittest.TestCase):
    def test_disabled_config_untouched(self):
        for c in (None,NS(),NS(additional_config={}),NS(additional_config={"qwen4_sm120_bi":False})):
            self.assertFalse(policy.require_config(c,False))

    def test_supported(self):
        self.assertTrue(policy.require_config(config(),True))

    def test_unsupported(self):
        for group,field,value in (
            ("model_config","enforce_eager",False),("model_config","dtype","torch.float16"),
            ("cache_config","cache_dtype","fp8"),("cache_config","enable_prefix_caching",True),
            ("cache_config","use_replayssm",True),("cache_config","use_kda_recoverssm",True),
            ("scheduler_config","async_scheduling",True),("scheduler_config","max_num_batched_tokens",64),
            ("scheduler_config","max_num_scheduled_tokens",64),("scheduler_config","long_prefill_token_threshold",64),
            ("parallel_config","tensor_parallel_size",2),("parallel_config","pipeline_parallel_size",2),
            ("parallel_config","decode_context_parallel_size",2),
            (None,"speculative_config",object()),(None,"kv_transfer_config",object()),
            (None,"ec_transfer_config",object()),(None,"quant_config",object()),(None,"lora_config",object()),
        ):
            c=config();setattr(getattr(c,group) if group else c,field,value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                policy.require_config(c,True)
        c=config();c.additional_config["gdn_prefill_backend"]="flashinfer"
        with self.assertRaises(ValueError):policy.require_config(c,True)
        with self.assertRaises(ValueError):policy.require_config(config(),False)

    def test_boundary_examples(self):
        self.assertEqual(policy.limit_prefill(0,65,64),0)
        self.assertEqual(policy.limit_prefill(0,65,65),65)
        self.assertEqual(policy.limit_prefill(0,129,128),64)
        self.assertEqual(policy.limit_prefill(64,129,64),0)
        self.assertEqual(policy.limit_prefill(64,129,65),65)
        self.assertEqual(policy.limit_prefill(0,63,62),0)
        self.assertEqual(policy.limit_prefill(0,1,1),1)
        self.assertEqual(policy.limit_prefill(129,129,1),1)

    def test_exhaustive_full_budget_progress(self):
        # For any fresh prompt, repeated scheduling with an empty step of
        # >=65 tokens must terminate without a misaligned chunk or 1-token tail.
        cases=0
        for prompt in range(1,1025):
            for budget in (65,66,95,127,128,129,191,192,193,255,256,257,512,1024):
                computed=0
                while computed<prompt:
                    n=policy.limit_prefill(computed,prompt,min(budget,prompt-computed))
                    self.assertGreater(n,0,(prompt,budget,computed))
                    self.assertLessEqual(n,min(budget,prompt-computed))
                    self.assertTrue(not computed or n!=1)
                    computed+=n
                    if computed<prompt:
                        self.assertEqual(computed%64,0)
                        self.assertNotEqual(prompt-computed,1)
                self.assertEqual(computed,prompt)
                cases+=1
        self.assertEqual(cases,14336)

    def test_every_partial_budget(self):
        # Defer rather than send an invalid partial chunk.
        for prompt in range(2,258):
            for budget in range(1,prompt):
                n=policy.limit_prefill(0,prompt,budget)
                self.assertLessEqual(n,budget)
                self.assertEqual(n%64,0)
                self.assertNotEqual(prompt-n,1)

    def test_invalid_resume(self):
        for args in ((63,129,64),(64,65,1),(-1,65,64)):
            with self.assertRaises((ValueError,RuntimeError)):
                policy.limit_prefill(*args)

    def test_reproducible_patch(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"overlay";q=Path(d)/"candidate.patch"
            m=builder.build(p,q)
            self.assertEqual(set(m["files"]),set(builder.PINNED)|{builder.HELPER})
            self.assertEqual(q.read_bytes(),(ROOT/"patches/vllm/0002-qwen4-experimental-gdn-bi.patch").read_bytes())
            for rel,v in m["files"].items():
                self.assertEqual(builder.sha((p/rel).read_bytes()),v["candidate"])
                self.assertEqual(v["baseline"],builder.PINNED.get(rel))

if __name__=="__main__":
    unittest.main()
