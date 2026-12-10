"""CPU-only source and configuration guard regression for full BI overlay v2."""
import ast
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_qwen4_bi_indexer_candidate as builder
from test_gdn_bi_policy import config, policy

def require_indexer():
    original=(builder.BASE/builder.COMMON).read_text(encoding="utf-8")
    tree=ast.parse(builder.common(original))
    func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="require_indexer_config")
    ns={"require_qwen4_bi_config":policy.require_config,"envs":NS(VLLM_BATCH_INVARIANT=True)}
    exec(compile(ast.Module(body=[func],type_ignores=[]),"<indexer guard>","exec"),ns)
    return ns["require_indexer_config"],ns["envs"]

def fixture():
    c=config()
    c.model_config.max_model_len=1024
    c.model_config.uses_mrope=True
    c.scheduler_config.max_num_seqs=4
    text=c.model_config.hf_text_config
    vars(text).update(indexer_n_heads=4,indexer_kv_heads=1,indexer_head_dim=128,
        indexer_compress_ratio=4,indexer_budget=2048)
    c.attention_config=NS(resolve_indexer_kv_dtype=lambda _: "fp8",hisparse_config=None)
    c.kernel_config=NS(sparse_indexer_topk_backend="auto")
    return c

class IndexerOverlayTests(unittest.TestCase):
    def test_reproducible(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"overlay";q=Path(d)/"candidate.patch"
            m=builder.build(p,q)
            self.assertEqual(len(m["files"]),10)
            self.assertEqual(q.read_bytes(),(ROOT/"patches/vllm/0005-qwen4-indexer-experimental-bi.patch").read_bytes())
            for rel,v in m["files"].items():
                self.assertEqual(builder.ple.core.sha((p/rel).read_bytes()),v["candidate"])
    def test_disabled_unchanged(self):
        guard,_=require_indexer()
        self.assertFalse(guard(None))
        self.assertFalse(guard(NS(additional_config={})))
        self.assertFalse(guard(NS(additional_config={"qwen4_sm120_bi":False})))
    def test_supported(self):
        guard,_=require_indexer()
        self.assertTrue(guard(fixture()))
    def test_unsupported(self):
        guard,envs=require_indexer()
        for group,key,value in (
            ("model_config","max_model_len",1025),
            ("model_config","uses_mrope",False),
            ("scheduler_config","max_num_batched_tokens",1025),
            ("scheduler_config","max_num_seqs",5),
            ("kernel_config","sparse_indexer_topk_backend","flashinfer_gvr2"),
            ("attention_config","hisparse_config",object()),
            ("attention_config","resolve_indexer_kv_dtype",lambda _: "bf16"),
            ("cache_config","enable_prefix_caching",True),
        ):
            c=fixture();setattr(getattr(c,group),key,value)
            with self.subTest(field=key),self.assertRaises(ValueError):guard(c)
        for key,value in (("indexer_n_heads",8),("indexer_kv_heads",2),("indexer_head_dim",256),
                          ("indexer_compress_ratio",8),("indexer_budget",4096)):
            c=fixture();setattr(c.model_config.hf_text_config,key,value)
            with self.subTest(field=key),self.assertRaises(ValueError):guard(c)
        envs.VLLM_BATCH_INVARIANT=False
        with self.assertRaises(ValueError):guard(fixture())

if __name__=="__main__":
    unittest.main()
