"""CPU checks for scoped strict selection overlay and route evidence."""
import sys,unittest,tempfile,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments"),str(ROOT/"tests")]
import build_qwen4_threshold_candidate as b
import qwen4_threshold_regression_v1 as w
import check_qwen4_threshold_regression as c
import check_qsa_threshold_strict_benchmark as p
import test_qwen4_hc_down_candidate as hc_tests
class ThresholdCandidateTests(unittest.TestCase):
    def test_exact_overlay_delta(self):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);old=b.hc.build(r/"old");new=b.build(r/"new",r/"delta.patch")
            self.assertEqual(set(new["files"]),set(old["files"])|{b.HELPER})
            self.assertEqual({k for k in old["files"] if old["files"][k]!=new["files"][k]},{b.POLICY,b.LAYER,b.OPS})
            self.assertEqual(new["dependencies"],old["dependencies"])
            self.assertEqual((r/"delta.patch").read_bytes(),(ROOT/"patches/vllm/0011-qwen4-sm120-strict-threshold.patch").read_bytes())
            b.hc.archive(r/"new",r/"new.zip")
            self.assertEqual(b.sha((r/"new.zip").read_bytes()),"a33d5b3204fd4f80423685507f181ec731923385de100e4e05154da2b81ebd5b")
            self.assertTrue(callable(c.base_checker(new)))
    def test_policy(self):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t)/"overlay";b.build(r);ns={};exec(compile((r/b.POLICY).read_bytes(),b.POLICY,"exec"),ns)
        fixture=hc_tests.HcDownIntegrationTests()
        x=fixture.supported();x.additional_config[b.FLAG]=True
        self.assertTrue(ns["require_config"](x,True))
        for name in ("qwen4_sm120_bi","qwen4_sm120_bi_hc_down","qwen4_sm120_bi_long_context"):
            x=fixture.supported();x.additional_config[b.FLAG]=True;x.additional_config[name]=False
            with self.assertRaises(ValueError):ns["require_config"](x,True)
        x=fixture.supported();x.additional_config[b.FLAG]=True;x.scheduler_config.max_num_batched_tokens=256
        with self.assertRaises(ValueError):ns["require_config"](x,True)
    def test_route_contract(self):
        s=w.transform(w.hc.budget.PARENT.read_text(encoding="utf8"));compile(s,str(w.SELF),"exec")
        r=dict(steps=[[[0,0,128,128]]],trace=dict(threshold_calls=10,canonical_calls=10,canonical_rows=1280,threshold_fast_rows=1280,threshold_recovered_rows=0,competitive_rows=0))
        self.assertEqual(c.route_counts([r])["total_rows"],1280)
        r["trace"]["legacy_canonical_calls"]=1
        with self.assertRaises(ValueError):c.route_counts([r])
    def test_v2_import_provenance_before_audit(self):
        import qwen4_threshold_regression_v2 as v2
        source=v2.transform(v2.hc.budget.PARENT.read_text(encoding="utf8"))
        compile(source,"<strict-threshold-transformed-v2>","exec")
        self.assertLess(source.index("from vllm.v1 import qwen4_bi_qsa_threshold_safe\n"),source.index("assert all(name in sys.modules"))
        self.assertEqual(source.count("assert all(name in sys.modules"),1)
        self.assertEqual(source.replace("    from vllm.v1 import qwen4_bi_qsa_threshold_safe\n","",1),w.transform(w.hc.budget.PARENT.read_text(encoding="utf8")))
    def test_v3_missing_import_guard(self):
        import build_qwen4_threshold_candidate_v2 as fixed
        import qwen4_threshold_regression_v3 as v3
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);a=b.build(root/"old");z=fixed.build(root/"new",root/"delta.patch")
            self.assertEqual({k for k in a["files"] if a["files"][k]!=z["files"][k]},{b.LAYER})
            old=(root/"old"/b.LAYER).read_text(encoding="utf8")
            new=(root/"new"/b.LAYER).read_text(encoding="utf8")
            self.assertEqual(new.replace("import vllm.envs as envs\n","",1),old)
            self.assertIn("envs",fixed.unresolved(old))
            self.assertNotIn("envs",fixed.unresolved(new))
            self.assertEqual(z["files"][b.LAYER]["candidate"],v3.LAYER_SHA)
            self.assertEqual((root/"delta.patch").read_bytes(),(ROOT/"patches/vllm/0012-qwen4-threshold-indexer-env-import.patch").read_bytes())
            b.hc.archive(root/"new",root/"fixed.zip")
            self.assertEqual(b.sha((root/"fixed.zip").read_bytes()),"34246f5f0f903c83c052cebbdb1850e8cde4f7f39657d5fae81fa197913d81d6")
    def test_static_global_resolution_negative(self):
        import build_qwen4_threshold_candidate_v2 as fixed
        self.assertEqual(fixed.unresolved("def f(): return missing_name()"),{"missing_name"})
        self.assertEqual(fixed.unresolved("import math as m\ndef f(): return m.sqrt(2)"),set())
    def test_strict_certificate_timing(self):
        h="a"*64
        e=dict(exact_rows=2,output_sha256=h,status=[1,2])
        self.assertTrue(p.evidence(e,2,h,"strict",[64,513]))
        self.assertFalse(p.evidence(e,2,h,"strict",[64,512]))
        self.assertFalse(p.evidence(e,2,h,"threshold",[64,513]))
if __name__=="__main__":unittest.main()
