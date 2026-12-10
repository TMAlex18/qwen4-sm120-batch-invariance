"""CPU coverage for budget candidate transforms and real-trace acceptance."""
import hashlib,importlib.util,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qwen4_budget258_performance as c
import audit_qwen4_scheduler_budget as replay
import build_qwen4_bi_long_candidate as v4
class BudgetTests(unittest.TestCase):
    def test_source_transform(self):
        p=ROOT/"experiments/qwen4_budget258_performance_v1.py"
        spec=importlib.util.spec_from_file_location("budget",p);w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
        parent=ROOT/"experiments/qwen4_warmed_performance_v1.py"
        self.assertEqual(w.sha(parent),w.PARENT_SHA)
        src=parent.read_text(encoding="utf8");out=w.transform(src);compile(out,str(p),"exec")
        self.assertIn("max_num_batched_tokens=258,",out)
        self.assertNotIn("max_num_batched_tokens=256,",out)
        self.assertIn('self.max_num_scheduled_tokens==258',out)
        with self.assertRaises(AssertionError):w.transform(src.replace("max_num_batched_tokens=256,","max_num_batched_tokens=260,"))
    def test_archived_groups(self):
        ref=c.read(c.ARCHIVE/"bi_eager.json");self.assertEqual(len(c.expected_outputs(ref)),23)
        ref["samples"][0]["requests"][0]["ids"][0]+=1
        with self.assertRaises(ValueError):c.expected_outputs(ref)
    def test_schedule_contract(self):
        plan=c.base.build();p=next(p for p in plan["profiles"] if p["name"]=="generate_4096_b4")
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"v4";v4.build(folder);policy=replay.load_policy(folder/replay.POLICY)
            steps=replay.simulate([len(plan["prompts"][k]) for k in p["prompts"]],p["output_tokens"],258,bi=True,adaptive=False,limit_prefill=policy.limit_prefill)
            self.assertEqual(c.check_steps({"steps":steps,"replays":[]},p,plan,policy,False)["total_steps"],127)
            with self.assertRaises(ValueError):c.check_steps({"steps":steps[:-1],"replays":[]},p,plan,policy,False)
            with self.assertRaises(ValueError):c.check_steps({"steps":steps,"replays":[{}]},p,plan,policy,False)
if __name__=="__main__":unittest.main()
