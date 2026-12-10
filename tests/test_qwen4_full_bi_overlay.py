"""Source-level regression for QSA fixed-2 experimental routing."""
import ast
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_qwen4_bi_candidate as builder

def dispatch(source,arch):
    tree=ast.parse(source)
    names={"_select_config","_select_sm120_config","_select_sm90_config","_select_sm100_config"}
    tree=ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names],type_ignores=[])
    ns={"triton":SimpleNamespace(cdiv=lambda a,b:(a+b-1)//b)}
    for name in ("sm120","sm90","sm100","sm80"):
        ns["_is_"+name]=lambda n=name:arch==n
    exec(compile(tree,"<dispatch>","exec"),ns)
    return ns["_select_config"]

class FullOverlayTests(unittest.TestCase):
    def test_reproducible(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"overlay";q=Path(d)/"patch"
            manifest=builder.build(p,q)
            self.assertEqual(len(manifest["files"]),7)
            self.assertEqual(q.read_bytes(),(ROOT/"patches/vllm/0003-qwen4-fixed2-qsa-route.patch").read_bytes())
            for rel,v in manifest["files"].items():
                self.assertEqual(builder.sha((p/rel).read_bytes()),v["candidate"])

    def test_dispatch_default_unchanged(self):
        source=(builder.gdn.BASE/builder.OPS).read_text(encoding="utf-8")
        changed=builder.ops(source)
        for arch in ("sm120","sm90","sm100","sm80","generic"):
            a,b=dispatch(source,arch),dispatch(changed,arch)
            for rows in (1,8,12,16,17,32,64,128,256,512,2048,8192):
                for kv in (1,2,8):
                    for prefill in (False,True):
                        for fp8 in (False,True):
                            for cols in (1,63,64,65,2051):
                                self.assertEqual(a(rows,kv,prefill,cols,fp8),
                                                 b(rows,kv,prefill,cols,fp8,bi_fixed_split=False))

    def test_fixed2(self):
        source=(builder.gdn.BASE/builder.OPS).read_text(encoding="utf-8")
        changed=builder.ops(source)
        b=dispatch(changed,"sm120")
        for rows in (1,4,64,512,8192):
            for prefill in (False,True):
                for cols in (1,64,65,2051):
                    tiles=math.ceil(cols/64)
                    self.assertEqual(b(rows,2,prefill,cols,False,bi_fixed_split=True),
                                     (64,2,tiles,min(tiles,2)))
        for args in ((1,1,False,2051,False),(1,2,False,2051,True),(1,2,False,0,False)):
            with self.assertRaises(ValueError):b(*args,bi_fixed_split=True)
        for arch in ("sm90","sm100","sm80","generic"):
            with self.assertRaises(ValueError):
                dispatch(changed,arch)(1,2,False,2051,False,bi_fixed_split=True)

if __name__=="__main__":
    unittest.main()
