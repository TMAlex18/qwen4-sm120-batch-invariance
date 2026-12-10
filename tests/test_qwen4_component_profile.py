"""CPU source/plan tests; no fabricated GPU result."""
import hashlib,importlib.util,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_qwen4_component_profile_plan as b
import check_qwen4_component_profile as c
class ProfilePlanTests(unittest.TestCase):
    def test_plan_identity(self):
        p=ROOT/"benchmarks/performance-sm120/qwen4_component_profile_plan_v1.json"
        self.assertEqual(b.encode(b.build()),p.read_bytes())
        self.assertEqual(c.sha(p),c.PLAN_SHA)
    def test_matched_and_unmatched(self):
        p=b.build();counts={m:0 for m in b.MODES};pairs=0
        for s in p["profiles"]:
            for m in b.MODES:
                rows=s["selected"][m];counts[m]+=len(rows)
                self.assertEqual(len(rows),len({r["step"] for r in rows}))
                for r in rows:
                    self.assertEqual(r["rows"],s["expected_steps"][m][r["step"]])
                    self.assertEqual(r["phase"],b.phase(r["rows"]))
            for r in s["pairs"]:
                pairs+=1
                self.assertEqual(s["expected_steps"]["off_eager"][r["off_eager"]],s["expected_steps"]["bi_eager"][r["bi_eager"]])
        self.assertEqual(pairs,23);self.assertEqual(counts,{"off_eager":30,"bi_eager":30})
    def test_compare_rejects_shape_drift(self):
        r={"rows":[[0,0,128,128]],"phase":"prefill","step":0,"intervals":{"model":{"sum_ms":1}}}
        q=dict(r,rows=[[0,0,128,64]])
        with self.assertRaises(ValueError):c.compare({"pair":r},{"pair":q})
    def test_worker_source_transform(self):
        p=ROOT/"experiments/qwen4_component_profile_v1.py"
        s=p.read_text(encoding="utf-8")
        old=sys.argv
        try:
            sys.argv=[str(p),"overlay","plan","output","off_eager",str(ROOT/"benchmarks/performance-sm120/qwen4_component_profile_plan_v1.json")]
            ns={"__file__":str(p)}
            exec(compile(s[:s.index('ns=dict(__name__=')],str(p),"exec"),ns)
            compile(ns["source"],str(p),"exec")
        finally:sys.argv=old
if __name__=="__main__":unittest.main()
