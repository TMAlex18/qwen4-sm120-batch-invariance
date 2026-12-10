"""CPU-only gate contract tests, never GPU evidence."""
import importlib.util,sys,unittest,tempfile,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qwen4_budget258_regression as c
class BudgetRegressionTests(unittest.TestCase):
    def test_worker_transform(self):
        p=ROOT/"experiments/qwen4_budget258_regression_v1.py"
        spec=importlib.util.spec_from_file_location("worker",p);w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
        self.assertEqual(w.sha(w.PARENT),w.PARENT_SHA)
        source=w.PARENT.read_text(encoding="utf8")
        out=w.transform(source);compile(out,str(p),"exec")
        self.assertIn("max_num_seqs=4,max_num_batched_tokens=258",out)
        self.assertIn("self.max_num_scheduled_tokens==258",out)
        with self.assertRaises(AssertionError):w.transform(source.replace("max_num_seqs=4,max_num_batched_tokens=256","max_num_seqs=4,max_num_batched_tokens=260"))
    def test_transformed_parent_validator(self):
        # Synthetic metadata-only fixture from accepted V4, to exercise the
        # expected-configuration delta. Final gate separately requires actual
        # expanded steps; this fixture is not evidence of a new configuration.
        report=c.ARCHIVE/"qwen4_full_bi_v4_regression_v1.json"
        records=c.ARCHIVE/"qwen4_full_bi_v4_regression_v1_records.jsonl"
        self.assertEqual(c.sha(report),c.REF_REPORT_SHA);self.assertEqual(c.sha(records),c.REF_RECORDS_SHA)
        d=c.load(report);d["params"]["max_num_batched_tokens"]=258;d["actual_config"]["max_num_batched_tokens"]=258
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"fixture.json";p.write_text(json.dumps(d),encoding="utf8")
            self.assertTrue(c.budget_checker()(p,records)["gate_pass"])
    def test_all_v4_outputs_and_negative(self):
        r=c.v4.rows(c.ARCHIVE/"qwen4_full_bi_v4_regression_v1_records.jsonl")
        self.assertEqual(c.compare_v4(r,r)["output_exact"],1162)
        # Alter one returned logprob while keeping its token IDs unchanged.
        import copy
        new=list(r);new[0]=copy.deepcopy(r[0]);top=new[0]["outputs"][0]["top"][0];k=next(iter(top));top[k]+=0.125
        x=c.compare_v4(new,r)
        self.assertEqual(x["token_exact"],1162);self.assertEqual(x["output_exact"],1161)
        self.assertEqual(len(x["failures"]),1)
if __name__=="__main__":unittest.main()
