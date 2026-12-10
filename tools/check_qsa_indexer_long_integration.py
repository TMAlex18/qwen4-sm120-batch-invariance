"""Independently validate the long-context QSA integration report and coverage."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="d897095b14e37c8f18018ba97d32b00dc2a8652b82ad74bed1350c48582d79ba"
HELPER_SHA="416195a87cfedb644a31287c77e20473c174ffffb01038e4f1757166274b6415"
ATTN_SHA="777c56279906b2ccdb4a2d699fa48fef432f4685c7651b1d7103168be4f01bef"
SOURCES={
    "vllm.models.qwen4_exp.common.qsa_indexer":"24bbe175c54f74f71f11017d7cc945c000c5631888f8d1b07f9ff6cc34dabf66",
    "vllm.models.qwen4_exp.nvidia.qsa_indexer":"36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202",
    "vllm.models.qwen4_exp.nvidia.ops.qsa_prepare":"afcb0f24173a1ecf376a5a7fd492064d958e63671aec37ca1e378694438e6dd7",
    "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer":"797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6",
    "vllm.models.qwen4_exp.nvidia.ops.qsa":"afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4",
}
GEOMETRY=dict(page=1088,compressed_page=272,ratio=4,raw_ring=4,index_heads=4,index_dim=128,
              main_heads=16,main_kv_heads=2,main_dim=256,topk=512,max_context=16384,max_step=1024)
LENS=[1,1,65,129];PRIOR=[1088,2051,2112,16255];TOTAL=[p+n for p,n in zip(PRIOR,LENS)]
FIELDS={"index_q","main_q","gate","selected","raw","compressed","main_kv","attention"}
HISTORY_FIELDS={"raw","compressed","main_kv"}
CONDS=["batch","repeat","reordered","relocated","padded_width","head_major","companions_changed"]
PARTS=[(2,[64,1]),(2,[63,2]),(3,[64,65]),(3,[63,66]),(3,[128,1])]

def require(ok,msg):
    if not ok:raise ValueError(msg)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_flags(m,fields):
    require(set(m)==fields and all(type(v) is bool for v in m.values()),"tensor check schema")
    return all(m.values())

def check_row(r):
    i=r["request"]
    require(type(i) is int and 0<=i<4,"request identity")
    expected=sum((p+1)//4>512 for p in range(PRIOR[i],TOTAL[i]))
    require(type(r["competitive_rows"]) is int and r["competitive_rows"]==expected,"competitive row coverage")
    require(type(r["tie_rows"]) is int and 0<=r["tie_rows"]<=expected,"boundary tie count")
    require(type(r["slots_untouched"]) is bool and type(r["canonical"]) is bool,"verdict flags")
    same=check_flags(r["checks"],FIELDS)
    return same and r["canonical"] and r["slots_untouched"]

def validate(d,verify_local=True):
    require("error" not in d,"worker error")
    require(d["probe_sha256"]==PROBE_SHA and d["helper_sha256"]==HELPER_SHA and d["attention_sha256"]==ATTN_SHA
            and d["sources"]==SOURCES,"source identity")
    if verify_local:
        require(digest(ROOT/"experiments/qsa_indexer_long_integration_probe_v1.py")==PROBE_SHA,"local probe digest")
        require(digest(ROOT/"prototypes/vllm/v1/qwen4_bi_qsa_topk.py")==HELPER_SHA,"local helper digest")
        require(digest(ROOT/"benchmarks/qsa-indexer-sm120/qsa_indexer_canonical_v1.json")==
                "2ceb53590d4e253415ebbfa83bad3d0ba29deff5d8be09e5fea8de586ccb3dc0","prior canonical evidence")
    require(d["capability"]==[12,0] and "RTX PRO 6000" in d["device"],"hardware")
    require(d["seed"]==20261212 and d["geometry"]==GEOMETRY and d["lengths"]==LENS and
            d["prior"]==PRIOR and d["totals"]==TOTAL and d["pages"]==[2,2,3,16],"fixture geometry")
    expected=[]
    for group,base in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
        for c in CONDS:
            order=([1,0,3,2] if group=="mixed" else base[::-1]) if c=="reordered" else base
            expected.extend((group,c,i) for i in (order[:1] if c=="companions_changed" else order))
    rows=d["rows"];parts=d["partitions"];history=d["history_partitions"];ref=d["reference"]
    require(len(expected)==len(rows)==51 and [(r["group"],r["condition"],r["request"]) for r in rows]==expected,"batch coverage")
    require([(r["request"],r["parts"]) for r in parts]==PARTS,"final partition coverage")
    require([(r["request"],r["history_chunk"],r["baseline_chunk"]) for r in history]==[(1,511,1024),(2,511,1024),(3,511,1024)],"history partition coverage")
    expected_ref=[(i,j,PRIOR[i]+j) for i in range(4) for j in sorted(set((0,LENS[i]-1)))]
    require([(r["request"],r["query"],r["position"]) for r in ref]==expected_ref,"attention reference coverage")
    for r in ref:
        seq=r["position"]+1
        require(r["selected_tokens"]==4*min(seq//4,512)+seq%4,"reference selected token count")
        require(all(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>=0 for k in ("rel_l2","max_abs")),"invalid reference error")
    row_pass=[check_row(r) for r in rows]
    part_pass=[check_row(r) for r in parts]
    history_pass=[check_row(r) and check_flags(r["history_checks"],HISTORY_FIELDS) for r in history]
    reference_pass=all(r["rel_l2"]<=.015 for r in ref)
    passed=all(row_pass+part_pass+history_pass) and reference_pass
    require(d["pass_gate"] is passed,"reported gate")
    all_rows=rows+parts+history
    return dict(batch_exact=sum(row_pass),batch_total=len(rows),partition_exact=sum(part_pass),partition_total=len(parts),
        history_exact=sum(history_pass),history_total=len(history),tensor_comparisons=len(all_rows)*len(FIELDS)+len(history)*len(HISTORY_FIELDS),
        exact_tensor_comparisons=sum(sum(r["checks"].values()) for r in all_rows)+sum(sum(r["history_checks"].values()) for r in history),
        canonical_comparisons=sum(r["canonical"] for r in all_rows),untouched_comparisons=sum(r["slots_untouched"] for r in all_rows),
        competitive_query_rows=sum(r["competitive_rows"] for r in all_rows),boundary_tie_query_rows=sum(r["tie_rows"] for r in all_rows),
        reference_samples=len(ref),reference_max_rel_l2=max(r["rel_l2"] for r in ref),reference_pass=reference_pass,
        failed=[{k:r[k] for k in ("group","condition","request","parts","history_chunk","checks","canonical","slots_untouched","history_checks") if k in r}
                for r,ok in zip(all_rows,row_pass+part_pass+history_pass) if not ok],gate_pass=passed)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);a=p.parse_args()
    try:result=validate(json.loads(a.report.read_bytes()))
    except (OSError,KeyError,TypeError,ValueError) as e:p.exit(1,"INVALID REPORT: "+str(e)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(0 if result["gate_pass"] else 2)
