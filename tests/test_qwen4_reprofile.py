"""CPU-only plan and event-accounting contracts for the current reprofile."""
import sys,unittest,copy,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"experiments")]
import build_qwen4_reprofile_plan as p
import check_qwen4_component_reprofile as c
import qwen4_component_reprofile_v2 as w

class ReprofileTests(unittest.TestCase):
    def test_frozen_plan(self):
        d=c.frozen_plan()
        self.assertEqual(len(d["profiles"]),8)
        counts={m:sum(len(s["selected"][m]) for s in d["profiles"]) for m in p.MODES}
        self.assertEqual(counts,{"bi_eager":49,"bi_graph":49,"off_eager":51})
        self.assertEqual(sum(x["matched_off"] for s in d["profiles"] for x in s["selected"]["bi_eager"]),31)
        self.assertEqual(sum(x["execution"]=="graph" for s in d["profiles"] for x in s["selected"]["bi_graph"]),18)
        for s in d["profiles"]:
            for m in p.MODES:
                self.assertEqual(len(s["selected"][m]),len({x["key"] for x in s["selected"][m]}))
            self.assertEqual([x["key"] for x in s["selected"]["bi_eager"]],[x["key"] for x in s["selected"]["bi_graph"]])
    def test_worker_transforms(self):
        self.assertEqual(w.sha(w.PARENT),w.PARENT_SHA)
        self.assertEqual(w.sha(w.budget.__file__),w.BUDGET_SHA)
        for m in w.MODES:
            s=w.transform(w.PARENT.read_text(encoding="utf8"),m)
            compile(s,"<component-reprofile-v2>","exec")
            self.assertIn("ret=profile_replay(original_replay,self,desc)",s)
            self.assertIn("profile_observe_step(len(steps)-1,step)",s)
            self.assertEqual("qwen4_sm120_bi_threshold=True" in s,m!="off_eager")
            self.assertNotIn("observed_strict",s)
    def test_graph_root_only(self):
        x=dict(step=2,phase="decode",rows=[[0,130,128,1]],key="fixture",execution="graph",matched_off=True)
        r=dict(**x,calls=[dict(category="graph_replay",id=0,parent=None,stream_role="main",ms=3.,start_ms=0.,end_ms=3.)],counts={"graph_replay":1})
        self.assertEqual(c.validate_events(r,x,"bi_graph")["root_ms"],3.)
        r["calls"].insert(0,dict(category="moe",id=1,parent=0,stream_role="main",ms=1.,start_ms=1.,end_ms=2.))
        r["counts"]["moe"]=1
        with self.assertRaises(ValueError):c.validate_events(r,x,"bi_graph")
    def test_completed_prefix_recovery(self):
        import ast,tempfile,hashlib,json
        f=ROOT/"tools/run_qwen4_component_reprofile.py"
        tree=ast.parse(f.read_text(encoding="utf8"))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="ready_prefix")
        ns=dict(json=json,sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(),validate_arm=lambda work,m:{"mode":m})
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(f),"exec"),ns)
        ready=ns["ready_prefix"]
        modes=p.MODES;identity={"gpu_uuid":"test-only","boot_id":"test-only"};h=c.PLAN_SHA
        with tempfile.TemporaryDirectory() as t:
            work=Path(t)
            (work/"bi_eager.json").write_bytes(b"test-report")
            (work/"bi_eager.log").write_bytes(b"test-log")
            (work/"bi_eager_validation.json").write_text(json.dumps({"mode":"bi_eager"}),encoding="utf8")
            row=dict(mode="bi_eager",status="completed",report_status="completed",returncode=0,profile_count=16,
                     report_sha256=ns["sha"](work/"bi_eager.json"),log_sha256=ns["sha"](work/"bi_eager.log"))
            j=dict(schema=2,identity=identity,status="ready",modes=list(modes),plan_sha256=h,runs=[row])
            names={"journal.json","bi_eager.json","bi_eager.log"}
            self.assertEqual(ready(work,j,copy.deepcopy(j),names,identity,h,modes),1)
            with self.assertRaises(ValueError):ready(work,j,j,names|{"bi_graph.json"},identity,h,modes)
            with self.assertRaises(ValueError):ready(work,j,dict(j,status="running"),names,identity,h,modes)
            with self.assertRaises(ValueError):ready(work,j,j,names,identity,"wrong-plan",modes)
            (work/"bi_eager.log").write_bytes(b"changed")
            with self.assertRaises(ValueError):ready(work,j,j,names,identity,h,modes)
    def test_audit_and_pair_contract(self):
        d=c.frozen_plan();bench=c.build_benchmark();spec=next(x for x in d["profiles"] if x["name"]=="generate_16320_b4")
        profile=next(x for x in bench["profiles"] if x["name"]==spec["name"])
        for m,(f,h) in p.REFS.items():
            s=next(x for x in c.load(f)["warmups"] if x["repeat"]==0 and x["profile"]==spec["name"])
            c.audit_sample(s,profile,bench,m,True)
        a=dict(profile="fixture",rows=[[0,128,128,1]],phase="decode",execution="eager",step=1,ms={"model":10.})
        b=dict(a,execution="graph",ms={"graph_replay":6.})
        self.assertEqual(c.pair({"x":a},{"x":b},"test",True)["pair_count"],1)
        self.assertEqual(c.pair({"x":a},{"x":b},"test")["pair_count"],0)
        b["rows"]=[[0,129,128,1]]
        with self.assertRaises(ValueError):c.pair({"x":a},{"x":b},"test",True)
if __name__=="__main__":unittest.main()
