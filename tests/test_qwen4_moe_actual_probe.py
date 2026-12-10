"""CPU contracts for actual-input routed MoE and shared-path isolation."""
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"experiments"),str(ROOT/"tools")]
import qwen4_moe_actual_probe_v1 as w
import check_qwen4_moe_actual_probe as c

class MoEActualProbeTests(unittest.TestCase):
    def test_pinned_actual_plan(self):
        self.assertEqual(w.sha(w.parent.__file__),w.PARENT_SHA)
        self.assertEqual(w.sha(c.PLAN),w.SELECTION_SHA)
        specs,keys=c.expected()
        self.assertEqual(len(keys),27)
        self.assertEqual(len(set(keys)),27)
        self.assertEqual(set(l for _,_,l in keys),{0,19,39})
        widths={sum(r[-1] for r in specs[p]["expected_steps"]["bi_eager"][i]) for p,i,l in keys}
        self.assertEqual(widths,{1,2,4,65,128,129,192,256,258})
    def test_fixed_config_scope(self):
        self.assertEqual(w.tile("reference"),w.REFERENCE)
        for name in w.TILES:
            a=w.tile(name)
            self.assertEqual({k:v for k,v in a.items() if k not in ("BLOCK_SIZE_M","BLOCK_SIZE_N")},
                             {k:v for k,v in w.REFERENCE.items() if k not in ("BLOCK_SIZE_M","BLOCK_SIZE_N")})
            self.assertEqual((a["BLOCK_SIZE_K"],a["SPLIT_K"],a["GROUP_SIZE_M"]),(32,1,8))
    def test_partitions_and_alignment(self):
        for m in (1,2,4,65,128,129,192,256,258):
            a=w.partitions(m)
            self.assertEqual(a["full"],list(range(m)))
            self.assertEqual(len(set(tuple(x) for x in a.values())),len(a))
            self.assertTrue(all(len(set(x))==len(x) and all(0<=i<m for i in x) for x in a.values()))
            if m>9:self.assertIn(7,{len(x) for x in a.values()});self.assertIn(8,{len(x) for x in a.values()});self.assertIn(9,{len(x) for x in a.values()})
        ids=[list(range(8)) for _ in range(9)]
        self.assertEqual(w.padding(ids[:8],64)["padded_rows"],4096)
        self.assertTrue(w.padding(ids[:8],64)["naive"])
        self.assertFalse(w.padding(ids,64)["naive"])
        self.assertEqual(w.padding(ids,64)["padded_rows"],512)
        self.assertEqual(w.padding(ids,16)["padded_rows"],128)
        self.assertEqual(sum(w.padding(ids,16)["histogram"]),72)
        with self.assertRaises(AssertionError):w.padding([[0]*8],16)
    def test_exact_verdict(self):
        h="a"*64;g="b"*64
        self.assertTrue(c.verdict(dict(exact=True,actual_sha256=h,reference_sha256=h)))
        self.assertFalse(c.verdict(dict(exact=False,actual_sha256=h,reference_sha256=g)))
        with self.assertRaises(ValueError):c.verdict(dict(exact=True,actual_sha256=h,reference_sha256=g))
    def test_transform(self):
        s=w.transform(w.parent.PARENT.read_text(encoding="utf8"))
        compile(s,"<actual-moe-isolation-v1>","exec")
        self.assertIn("run_moe_probe(run,report,save,mode,plan,verify_sources,verify_imports,telemetry)",s)
        self.assertIn("profile_observe_step(len(steps)-1,step)",s)
        self.assertIn("qwen4_sm120_bi_threshold=True",s)
        self.assertNotIn("    run_component_profile(run,report",s)
        self.assertNotIn("    for repeat in range(plan",s)
if __name__=="__main__":unittest.main()
