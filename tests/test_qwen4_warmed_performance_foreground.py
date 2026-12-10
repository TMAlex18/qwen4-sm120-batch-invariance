"""CPU-only journal integrity tests; synthetic fixture is not GPU evidence."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("foreground",ROOT/"experiments/qwen4_warmed_performance_foreground_v2.py")
fg=importlib.util.module_from_spec(spec);spec.loader.exec_module(fg)

class ForegroundTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.work=Path(self.tmp.name);self.identity=dict(gpu="SM120",gpu_uuid="GPU-fixture",boot_id="fixture")
        self.status=fg.new_journal("test",self.identity)
    def arm(self,mode,rc=0,timed=70):
        report=self.work/(mode+".json");log=self.work/(mode+".log")
        fg.save(report,dict(status="completed",completed_timed=timed));log.write_text("fixture")
        row=dict(mode=mode,status="running");self.status["runs"].append(row)
        return fg.finish_row(self.status,row,report,log,rc)
    def test_mode_order(self):
        fg.check_next(self.work,self.status,"off_eager",self.identity)
        with self.assertRaises(RuntimeError):fg.check_next(self.work,self.status,"bi_eager",self.identity)
        self.assertTrue(self.arm("off_eager"))
        fg.check_next(self.work,self.status,"bi_eager",self.identity)
        with self.assertRaises(RuntimeError):fg.check_next(self.work,self.status,"off_eager",self.identity)
    def test_changed_boot_or_gpu(self):
        for k in ("boot_id","gpu_uuid"):
            with self.assertRaises(RuntimeError):fg.check_next(self.work,self.status,"off_eager",dict(self.identity,**{k:"different"}))
    def test_modified_log(self):
        self.arm("off_eager");(self.work/"off_eager.log").write_text("tampered")
        with self.assertRaises(RuntimeError):fg.check_next(self.work,self.status,"bi_eager",self.identity)
    def test_failed_arm(self):
        self.assertFalse(self.arm("off_eager",rc=1));self.assertEqual(self.status["status"],"partial_failure")
        with self.assertRaises(RuntimeError):fg.check_next(self.work,self.status,"off_eager",self.identity)
    def test_incomplete_arm(self):
        self.assertFalse(self.arm("off_eager",timed=69));self.assertEqual(self.status["status"],"partial_failure")
    def test_existing_output(self):
        (self.work/"off_eager.json").write_text("{}")
        with self.assertRaises(RuntimeError):fg.check_next(self.work,self.status,"off_eager",self.identity)
    def test_running_rejected(self):
        self.status["status"]="running"
        with self.assertRaises(RuntimeError):fg.check_next(self.work,self.status,"off_eager",self.identity)
    def test_completed_suite(self):
        for mode in fg.MODES:
            fg.check_next(self.work,self.status,mode,self.identity);self.assertTrue(self.arm(mode))
        self.assertEqual(self.status["status"],"completed")
        self.assertEqual([r["mode"] for r in self.status["runs"]],list(fg.MODES))
    def test_run_id(self):
        self.assertEqual(fg.run_name("g4-r2"),"qwen4-warmed-performance-g4-r2")
        for x in ("","../other","/tmp","a b","a"*49):
            with self.assertRaises(RuntimeError):fg.run_name(x)

if __name__=="__main__":unittest.main()
