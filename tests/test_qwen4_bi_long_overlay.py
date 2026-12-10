"""CPU/source regression checks for the separately opted-in V4 overlay."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_qwen4_bi_long_candidate as builder
from test_gdn_bi_policy import config,policy

def fixture():
    c=config()
    c.model_config.max_model_len=1024
    c.model_config.uses_mrope=True
    c.scheduler_config.max_num_seqs=4
    vars(c.model_config.hf_text_config).update(indexer_n_heads=4,indexer_kv_heads=1,
        indexer_head_dim=128,indexer_compress_ratio=4,indexer_budget=2048)
    c.attention_config=NS(resolve_indexer_kv_dtype=lambda _: "fp8",hisparse_config=None)
    c.kernel_config=NS(sparse_indexer_topk_backend="auto")
    return c

def guard():
    src=builder.common(builder.prior.prior.common((builder.BASE/builder.COMMON).read_text(encoding="utf-8")))
    t=ast.parse(src)
    names={"require_indexer_config","long_indexer_enabled"}
    ns=dict(require_qwen4_bi_config=policy.require_config,envs=NS(VLLM_BATCH_INVARIANT=True))
    exec(compile(ast.Module(body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names],
        type_ignores=[]),"<guard>","exec"),ns)
    return ns["require_indexer_config"],ns["envs"]

class LongOverlayTests(unittest.TestCase):
    def test_explicit_long_optin(self):
        g,e=guard();c=fixture()
        self.assertTrue(g(c))
        c.model_config.max_model_len=16384
        with self.assertRaises(ValueError):g(c)
        c.additional_config["qwen4_sm120_bi_long_context"]=True
        self.assertTrue(g(c))
        c.model_config.max_model_len=16385
        with self.assertRaises(ValueError):g(c)
    def test_fail_closed(self):
        g,e=guard();c=fixture();c.additional_config["qwen4_sm120_bi_long_context"]=True
        c.additional_config["qwen4_sm120_bi"]=False
        with self.assertRaises(ValueError):g(c)
        c=fixture();c.additional_config["qwen4_sm120_bi_long_context"]=True
        for group,key,value in (("scheduler_config","max_num_batched_tokens",1025),
            ("scheduler_config","max_num_seqs",5),("model_config","uses_mrope",False)):
            q=fixture();q.additional_config["qwen4_sm120_bi_long_context"]=True
            setattr(getattr(q,group),key,value)
            with self.assertRaises(ValueError):g(q)
        e.VLLM_BATCH_INVARIANT=False
        with self.assertRaises(ValueError):g(c)
    def test_reproducible_and_narrow(self):
        with TemporaryDirectory() as tmp:
            a=Path(tmp)/"v3";b=Path(tmp)/"v4";p=Path(tmp)/"patch"
            old=builder.prior.build(a);new=builder.build(b,p)
            self.assertEqual(len(new["files"]),13)
            self.assertEqual(new["dependencies"],old["dependencies"])
            for rel,h in old["files"].items():
                self.assertEqual(h["baseline"],new["files"][rel]["baseline"])
                if rel not in (builder.COMMON,builder.NVIDIA):
                    self.assertEqual(h,new["files"][rel])
                    self.assertEqual((a/rel).read_bytes(),(b/rel).read_bytes())
            for rel,h in new["files"].items():
                self.assertEqual(builder.sha((b/rel).read_bytes()),h["candidate"])
            self.assertEqual(p.read_bytes(),(ROOT/"patches/vllm/0007-qwen4-canonical-indexer-long-context.patch").read_bytes())
    def test_legacy_topk_branch_unchanged(self):
        old=(builder.BASE/builder.OPS).read_text(encoding="utf-8")
        new=builder.ops(old)
        def topk_body(src):
            t=ast.parse(src)
            return next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=="_topk").body
        a,b=topk_body(old),topk_body(new)
        self.assertIsInstance(b[0],ast.If)
        self.assertEqual(ast.dump(ast.Module(body=a,type_ignores=[])),
                         ast.dump(ast.Module(body=b[1:],type_ignores=[])))

if __name__=="__main__":unittest.main()
