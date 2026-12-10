"""CPU coverage checks for the long-context integration verifier."""
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import check_qsa_indexer_long_integration as c

def row(i):
    return dict(request=i,checks=dict.fromkeys(c.FIELDS,True),slots_untouched=True,canonical=True,
        competitive_rows=sum((p+1)//4>512 for p in range(c.PRIOR[i],c.TOTAL[i])),tie_rows=0)

def fixture():
    d=dict(probe_sha256=c.PROBE_SHA,helper_sha256=c.HELPER_SHA,attention_sha256=c.ATTN_SHA,sources=c.SOURCES,
        device="NVIDIA RTX PRO 6000",capability=[12,0],seed=20261212,geometry=c.GEOMETRY,lengths=c.LENS,
        prior=c.PRIOR,totals=c.TOTAL,pages=[2,2,3,16],rows=[],partitions=[],history_partitions=[],reference=[],pass_gate=True)
    for g,base in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
        for cond in c.CONDS:
            order=([1,0,3,2] if g=="mixed" else base[::-1]) if cond=="reordered" else base
            for i in (order[:1] if cond=="companions_changed" else order):
                d["rows"].append(dict(group=g,condition=cond,**row(i)))
    for i,parts in c.PARTS:d["partitions"].append(dict(parts=parts,**row(i)))
    for i in (1,2,3):d["history_partitions"].append(dict(history_chunk=511,baseline_chunk=1024,
        history_checks=dict.fromkeys(c.HISTORY_FIELDS,True),**row(i)))
    for i in range(4):
        for j in sorted(set((0,c.LENS[i]-1))):
            seq=c.PRIOR[i]+j+1
            d["reference"].append(dict(request=i,query=j,position=seq-1,
                selected_tokens=4*min(seq//4,512)+seq%4,rel_l2=0.,max_abs=0.))
    return d

class TestChecker(unittest.TestCase):
    def test_full(self):
        d=c.validate(fixture(),False)
        self.assertTrue(d["gate_pass"])
        self.assertEqual(d["tensor_comparisons"],481)
        self.assertEqual(d["batch_total"],51)
    def test_missing_row(self):
        d=fixture();d["rows"].pop()
        with self.assertRaises(ValueError):c.validate(d,False)
    def test_bad_tensor(self):
        d=fixture();d["rows"][0]["checks"]["attention"]=False;d["pass_gate"]=False
        self.assertEqual(c.validate(d,False)["exact_tensor_comparisons"],480)
    def test_bad_competitive_count(self):
        d=fixture();d["rows"][0]["competitive_rows"]+=1
        with self.assertRaises(ValueError):c.validate(d,False)
    def test_history_failure(self):
        d=fixture();d["history_partitions"][0]["history_checks"]["raw"]=False;d["pass_gate"]=False
        self.assertEqual(c.validate(d,False)["history_exact"],2)
    def test_reference_failure(self):
        d=fixture();d["reference"][0]["rel_l2"]=.02;d["pass_gate"]=False
        self.assertFalse(c.validate(d,False)["reference_pass"])

if __name__=="__main__":unittest.main()
