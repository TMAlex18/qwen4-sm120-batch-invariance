"""Validate the canonical QSA selection candidate against the complete frozen audit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

PROBE_SHA="ca560ddb9840d72e1dd44f77b8fa01ac9bab1e7873ac5bb21676c9044bae06a9"
HELPER_SHA="416195a87cfedb644a31287c77e20473c174ffffb01038e4f1757166274b6415"
SOURCE_SHA="797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6"
FIXTURES=[
    ("page_boundary",[1087,1088,1089,2052],False),
    ("budget_boundary",[2047,2048,2052,4097],False),
    ("competitive",[2052,4097,8193,16384],False),
    ("ties",[2052,4097,8193,16384],True),
]
ROWS=[5,17,33,65]
CONDITIONS=["batch","repeat","reverse","relocated","padded_width","small_workspace","changed_companions","duplicate_target"]

def require(ok,msg):
    if not ok:raise ValueError(msg)

def nonnegative_number(x):
    return type(x) in (int,float) and math.isfinite(x) and x>=0

def validate_metric(r,n):
    require(r["rows"]==n,"query coverage")
    for k in ("score_exact_rows","ordered_exact_rows","set_exact_rows","boundary_tie_rows"):
        require(type(r[k]) is int and 0<=r[k]<=n,"comparison count")
    require(r["ordered_exact_rows"]<=r["set_exact_rows"],"ordered vs set consistency")
    require(nonnegative_number(r["max_score_abs"]),"score range")
    require((r["max_score_abs"]==0.0) or r["score_exact_rows"]<n,"score mismatch")
    for k in ("valid","optimal","canonical"):
        require(type(r[k]) is bool,"metric flag")

def totals(rows):
    return dict(comparisons=len(rows),query_rows=sum(r["rows"] for r in rows),
        ordered_exact_rows=sum(r["ordered_exact_rows"] for r in rows),
        set_exact_rows=sum(r["set_exact_rows"] for r in rows),
        score_exact_rows=sum(r["score_exact_rows"] for r in rows),
        fully_ordered_comparisons=sum(r["ordered_exact_rows"]==r["rows"] for r in rows),
        valid_comparisons=sum(r["valid"] for r in rows),
        optimal_comparisons=sum(r["optimal"] for r in rows),
        canonical_comparisons=sum(r["canonical"] for r in rows),
        boundary_tie_rows=sum(r["boundary_tie_rows"] for r in rows),
        max_score_abs=max(r["max_score_abs"] for r in rows))

def validate(d):
    require("error" not in d,"runtime error")
    require(d["probe_sha256"]==PROBE_SHA and d["source_sha256"]==SOURCE_SHA and d["helper_sha256"]==HELPER_SHA,"source identity")
    root=Path(__file__).resolve().parents[1]
    helper=root/"prototypes/vllm/v1/qwen4_bi_qsa_topk.py"
    require(hashlib.sha256(helper.read_bytes()).hexdigest()==HELPER_SHA,"local helper source")
    original=root/"benchmarks/qsa-indexer-sm120/qsa_indexer_competitive_v1.json"
    require(hashlib.sha256(original.read_bytes()).hexdigest()=="020b60302f253e81a3e65af9e96df688a5a7d0e866da40155c2175e00f9d8092","original negative-control report")
    require(d["capability"]==[12,0] and "RTX PRO 6000" in d["device"],"device")
    require(d["seed"]==20261211 and d["query_rows"]==ROWS and d["geometry"]==dict(page=272,compression=4,heads=4,dim=128,topk=512),"fixture")
    require([(g["name"],g["lengths"],g["ties"]) for g in d["fixtures"]]==FIXTURES,"fixture coverage")
    summary=[];all_rows=[];all_cross=[];all_reference=[]
    for g,(name,lengths,ties) in zip(d["fixtures"],FIXTURES):
        expected=[]
        for mode in ("prefill","decode"):
            for c in CONDITIONS:
                order=[3,2,1,0] if c=="reverse" else [0]*4 if c=="duplicate_target" else [0,1,2,3]
                for j,i in enumerate(order):
                    if c=="changed_companions" and i!=0:continue
                    expected.append((mode,c,i,j))
        rows=g["rows"];cross=g["cross_mode"];ref=g["reference"]
        require([(r["mode"],r["condition"],r["request"],r["occurrence"]) for r in rows]==expected and len(rows)==58,"batch test coverage")
        for r in rows:
            validate_metric(r,ROWS[r["request"]] if r["mode"]=="prefill" else 1)
            require(type(r["score_chunks"]) is int and r["score_chunks"]==len(r["logits_widths"]) and r["score_chunks"]>0,"workspace chunks")
            require(all(type(w) is int and 0<w<=18*272 for w in r["logits_widths"]),"logits width")
        require([(r["condition"],r["request"]) for r in cross]==[(c,i) for i in range(4) for c in ("singleton","batch")],"cross-mode coverage")
        for r in cross:validate_metric(r,1)
        expected_ref=[]
        for mode in ("prefill","decode"):
            for i,n in enumerate(lengths):
                js=[0,ROWS[i]//2,ROWS[i]-1] if mode=="prefill" else [ROWS[i]-1]
                expected_ref.extend((i,mode,j,(n-ROWS[i]+j+1)//4) for j in js)
        require([(r["request"],r["mode"],r["query_index"],r["visible_groups"]) for r in ref]==expected_ref,"FP64 sample coverage")
        require(all(nonnegative_number(r["max_abs"]) and nonnegative_number(r["rel_l2"]) for r in ref),"reference metrics")
        controls=g["observation_controls"]
        require(len(controls)==2 and all(type(v) is bool for v in controls),"observation controls")
        selection=all(r["valid"] and r["optimal"] and r["canonical"] and r["ordered_exact_rows"]==r["rows"] for r in rows+cross)
        scores=all(r["score_exact_rows"]==r["rows"] for r in rows+cross)
        accuracy=all(r["rel_l2"]<=.0005 for r in ref)
        flags=dict(selection_gate=selection,score_gate=scores,reference_gate=accuracy,
                   observation_gate=all(controls),strict_gate=selection and scores and accuracy and all(controls))
        require(all(g[k] is v for k,v in flags.items()),"fixture verdict")
        if name in ("competitive","ties"):
            require(any(r["mode"]=="prefill" and r["condition"]=="small_workspace" and r["score_chunks"]>1 for r in rows),"chunked workspace not exercised")
        if ties:
            require(any(r["boundary_tie_rows"]>0 for r in rows),"missing boundary ties")
        summary.append(dict(name=name,**flags,batch=totals(rows),cross_mode=totals(cross),
            reference_max_rel_l2=max(r["rel_l2"] for r in ref),
            first_order_failures=[dict(mode=r.get("mode","cross_mode"),condition=r["condition"],request=r["request"],ordered=r["ordered_exact_rows"],sets=r["set_exact_rows"],rows=r["rows"])
                                  for r in rows+cross if r["ordered_exact_rows"]!=r["rows"]][:8]))
        all_rows+=rows;all_cross+=cross;all_reference+=ref
    passed=all(g["strict_gate"] for g in summary)
    require(d["pass_gate"] is passed,"overall verdict")
    return dict(fixtures=summary,batch=totals(all_rows),cross_mode=totals(all_cross),
        reference_samples=len(all_reference),reference_max_rel_l2=max(r["rel_l2"] for r in all_reference),
        selection_gate=all(g["selection_gate"] for g in summary),
        score_gate=all(g["score_gate"] for g in summary),strict_gate=passed)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);a=p.parse_args()
    try:r=validate(json.loads(a.report.read_bytes()))
    except (OSError,ValueError,KeyError,TypeError) as e:p.exit(1,"INVALID REPORT: "+str(e)+"\n")
    print(json.dumps(r,indent=2,allow_nan=False))
    sys.exit(0 if r["strict_gate"] else 2)
