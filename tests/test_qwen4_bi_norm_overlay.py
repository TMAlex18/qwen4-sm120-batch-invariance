"""CPU checks for the narrow fixed-row gated RMSNorm overlay."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_qwen4_bi_norm_candidate as builder

class NormOverlayTests(unittest.TestCase):
    def test_reproducible_and_narrow(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)/"v2";out=Path(tmp)/"v3";patch=Path(tmp)/"patch"
            prior=builder.prior.build(base);new=builder.build(out,patch)
            self.assertEqual(len(new["files"]),11)
            self.assertEqual(new["dependencies"],{builder.NORM_SOURCE:builder.NORM_SHA})
            for rel,v in prior["files"].items():
                self.assertEqual(v["baseline"],new["files"][rel]["baseline"])
                if rel!=builder.REL:
                    self.assertEqual(v,new["files"][rel])
                    self.assertEqual((base/rel).read_bytes(),(out/rel).read_bytes())
            for rel,v in new["files"].items():
                self.assertEqual(builder.sha((out/rel).read_bytes()),v["candidate"])
            self.assertEqual(patch.read_bytes(),(ROOT/"patches/vllm/0006-qwen4-fixed-gdn-rmsnorm.patch").read_bytes())
    def test_non_bi_projection_uses_original_norm(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"v3";builder.build(p)
            t=ast.parse((p/builder.REL).read_text(encoding="utf-8"))
            c=next(x for x in t.body if isinstance(x,ast.ClassDef) and x.name=="QwenGatedDeltaNetAttention")
            fn=next(x for x in c.body if isinstance(x,ast.FunctionDef) and x.name=="_output_projection")
            ns={"torch":NS(Tensor=object)}
            exec(compile(ast.Module(body=[fn],type_ignores=[]),"<projection>","exec"),ns)
            calls=[]
            class FakeTensor:
                def flatten(self,dim):
                    calls.append(("flatten",dim));return "flattened"
            def norm(x,z):calls.append(("norm",x,z));return FakeTensor()
            def proj(x):calls.append(("proj",x));return ("result",None)
            got=ns["_output_projection"](NS(_qwen4_sm120_bi=False,norm=norm,out_proj=proj),"core","gate")
            self.assertEqual(got,"result")
            self.assertEqual(calls,[("norm","core","gate"),("flatten",-2),("proj","flattened")])
    def test_constructor_does_not_read_late_spec_flag(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"v3";builder.build(p)
            s=(p/builder.REL).read_text(encoding="utf-8")
            guard=s[s.index('        self._fused_gdn_gated_rms_norm = fused_gdn_gated_rms_norm'):s.index('        self.gdn_decode_kernel = envs.VLLM_GDN_DECODE_KERNEL')]
            self.assertNotIn("self.enable_fused_gdn_spec_decode",guard)
            self.assertIn("self.speculative_config is not None",guard)

if __name__=="__main__":unittest.main()
