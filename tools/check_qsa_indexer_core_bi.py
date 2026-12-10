"""Independently check the pinned short-context QSA indexer integration report."""
import argparse
import hashlib
import json
from pathlib import Path

PROBE_SHA = "b61c5be5b15605732e63c9967848b53318a1e699f4a1c703a146335efb97957a"
REPORT_SHA = "76297212f9ad2c84b29daee6cc1dfea25bb10e683bbf58c0d543710a154815c2"
SOURCES = {
    "vllm.models.qwen4_exp.common.qsa_indexer": "24bbe175c54f74f71f11017d7cc945c000c5631888f8d1b07f9ff6cc34dabf66",
    "vllm.models.qwen4_exp.nvidia.qsa_indexer": "36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202",
    "vllm.models.qwen4_exp.nvidia.ops.qsa_prepare": "afcb0f24173a1ecf376a5a7fd492064d958e63671aec37ca1e378694438e6dd7",
    "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer": "797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6",
}
FIELDS = {"index_q","main_q","gate","selected","raw","compressed","main_kv"}
PARTITIONS = [(65,[64,1]),(129,[64,65]),(193,[64,64,65]),(129,[63,66]),(9,[3,1,5]),(1024,[256,256,256,256])]
SHAPE = dict(index_heads=4,index_dim=128,main_heads=16,main_kv_heads=2,main_dim=256,ratio=4,raw_ring=4,page=1088,budget=2048,max_context=1024)

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def checks(r):
    need(set(r["checks"]) == FIELDS, "tensor coverage")
    need(all(type(v) is bool for v in r["checks"].values()), "invalid tensor check")
    need(type(r["selection_exact"]) is bool, "invalid selection check")
    return all(r["checks"].values()) and r["selection_exact"]

def validate(d):
    need("error" not in d, "worker error")
    need(d["probe_sha256"] == PROBE_SHA and d["sources"] == SOURCES, "source/probe mismatch")
    need(d["capability"] == [12,0] and "RTX PRO 6000" in d["device"], "hardware mismatch")
    need(d["shape"] == SHAPE and d["seed"] == 20261209 and d["lengths"] == [1,1,65,129] and d["prior"] == [67,63,0,64], "fixture mismatch")
    expected = []
    for g,order in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
        for c in ("batch","repeat","reordered","relocated","companions_changed"):
            ids = order[:1] if c == "companions_changed" else ([1,0,3,2] if g == "mixed" else order[::-1]) if c == "reordered" else order
            expected.extend((g,c,i) for i in ids)
    rows = d["rows"]
    need(len(rows)==len(expected)==35, "row count")
    need([(r["group"],r["condition"],r["request"]) for r in rows] == expected, "row coverage")
    row_pass = []
    for r in rows:
        need(type(r["slots_untouched"]) is bool, "invalid state isolation check")
        row_pass.append(checks(r) and r["slots_untouched"])
    partitions = d["partitions"]
    need([(r["length"],r["parts"]) for r in partitions] == PARTITIONS, "partition coverage")
    partition_pass = [checks(r) for r in partitions]
    passed = all(row_pass) and all(partition_pass)
    need(d["pass_gate"] is passed, "gate mismatch")
    return dict(exact_rows=sum(row_pass),total_rows=len(rows),partition_exact=sum(partition_pass),
                partition_total=len(partitions),tensor_comparisons=7*(len(rows)+len(partitions)),gate_pass=passed)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path)
    a=p.parse_args()
    try:
        raw=a.report.read_bytes()
        need(hashlib.sha256(raw).hexdigest()==REPORT_SHA, "archived report digest mismatch")
        result=validate(json.loads(raw))
        print(json.dumps(result,indent=2))
        raise SystemExit(0 if result["gate_pass"] else 2)
    except (KeyError,ValueError,TypeError,OSError) as e:
        p.exit(1,"INVALID REPORT: "+str(e)+"\n")
