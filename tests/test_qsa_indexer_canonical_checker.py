"""CPU-only coverage and metric consistency checks for competitive QSA audit."""
from pathlib import Path
import copy
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qsa_indexer_canonical as checker

def row(n,ties=0):
    return dict(rows=n,score_exact_rows=n,ordered_exact_rows=n,set_exact_rows=n,
                max_score_abs=0.0,valid=True,optimal=True,canonical=True,boundary_tie_rows=ties)

def fixture():
    d=dict(probe_sha256=checker.PROBE_SHA,source_sha256=checker.SOURCE_SHA,helper_sha256=checker.HELPER_SHA,
           capability=[12,0],device="NVIDIA RTX PRO 6000 Blackwell Server Edition",
           seed=20261211,query_rows=checker.ROWS,
           geometry=dict(page=272,compression=4,heads=4,dim=128,topk=512),
           fixtures=[],pass_gate=True)
    for name,lens,ties in checker.FIXTURES:
        g=dict(name=name,lengths=lens,ties=ties,rows=[],reference=[],cross_mode=[],
               observation_controls=[True,True],selection_gate=True,score_gate=True,
               reference_gate=True,observation_gate=True,strict_gate=True)
        for mode in ("prefill","decode"):
            for cond in checker.CONDITIONS:
                order=[3,2,1,0] if cond=="reverse" else [0]*4 if cond=="duplicate_target" else [0,1,2,3]
                for j,i in enumerate(order):
                    if cond=="changed_companions" and i!=0:continue
                    n=checker.ROWS[i] if mode=="prefill" else 1
                    width=[544,544] if cond=="small_workspace" and mode=="prefill" else [544]
                    g["rows"].append(dict(mode=mode,condition=cond,request=i,occurrence=j,
                        score_chunks=len(width),logits_widths=width,**row(n,int(ties))))
            for i,n in enumerate(lens):
                js=[0,checker.ROWS[i]//2,checker.ROWS[i]-1] if mode=="prefill" else [checker.ROWS[i]-1]
                for j in js:g["reference"].append(dict(request=i,mode=mode,query_index=j,
                    visible_groups=(n-checker.ROWS[i]+j+1)//4,max_abs=0.0,rel_l2=0.0))
        for i in range(4):
            for cond in ("singleton","batch"):g["cross_mode"].append(dict(condition=cond,request=i,**row(1)))
        d["fixtures"].append(g)
    return d

class CheckerTests(unittest.TestCase):
    def test_complete_shape(self):
        r=checker.validate(fixture())
        self.assertEqual(r["batch"]["comparisons"],232)
        self.assertEqual(r["cross_mode"]["comparisons"],32)
        self.assertEqual(r["reference_samples"],64)
        self.assertTrue(r["strict_gate"])
    def test_missing_row(self):
        d=fixture();d["fixtures"][0]["rows"].pop()
        with self.assertRaises(ValueError):checker.validate(d)
    def test_failed_selection_is_valid_evidence(self):
        d=fixture();g=d["fixtures"][3];r=g["rows"][0];r["ordered_exact_rows"]-=1
        g["selection_gate"]=False;g["strict_gate"]=False;d["pass_gate"]=False
        report=checker.validate(d)
        self.assertFalse(report["selection_gate"])
        self.assertTrue(report["score_gate"])
    def test_canonical_oracle_is_required(self):
        d=fixture();g=d["fixtures"][3];g["rows"][0]["canonical"]=False
        g["selection_gate"]=False;g["strict_gate"]=False;d["pass_gate"]=False
        self.assertFalse(checker.validate(d)["strict_gate"])
    def test_invalid_set_count(self):
        d=fixture();r=d["fixtures"][0]["rows"][0];r["set_exact_rows"]=0
        with self.assertRaises(ValueError):checker.validate(d)
    def test_tie_coverage(self):
        d=fixture()
        for r in d["fixtures"][-1]["rows"]:r["boundary_tie_rows"]=0
        with self.assertRaises(ValueError):checker.validate(d)

if __name__=="__main__":unittest.main()
