"""Prepare an exact decode-only Graph workload and coverage from accepted Eager 258.

This is CPU evidence from actual archived Eager steps. No graph execution
is inferred or represented as measured. Later validate candidate Eager
identity before allowing any Graph launch.
"""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from build_qwen4_decode_graph_regression_plan import fingerprint,encode
from check_qwen4_budget258_regression import REF_REPORT_SHA as V4_REPORT_SHA,REF_RECORDS_SHA as V4_RECORDS_SHA
from check_qwen4_budget258_regression import compare_v4
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"benchmarks/full-model-bi"
REF=ROOT/"benchmarks/performance-sm120/budget258-regression-v1"
PLAN_SHA="d36d2ad57598df5da159d83b8bf308f95a45e865dfa056aaf31d64cd5b892907"
REF_REPORT_SHA="325ddfe455482d4c8c02452c045fe7e69d65117d3f0e76038ac23c808b46e1bd"
REF_RECORDS_SHA="897533f8eae244d565f51ae77477529c4f0e75dc3fe90f16a1756348d8579e1f"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def rows(p):return [json.loads(l) for l in Path(p).read_text(encoding="utf8").splitlines()]
def descriptor(i,n):return dict(step=i,mode="FULL",tokens=n,requests=n,uniform=1,ubatches=1)
def expected_replays(steps):
    return [descriptor(i,len(step)) for i,step in enumerate(steps)
            if step and all(p>=q and n==1 for _,p,q,n in step)]
def compute_coverage(records):
    phases=Counter();widths=Counter();coverage=Counter();graph_calls=expanded=0
    eager_hc=0;eager_rows=0;expected=[]
    for r in records:
        steps=r["steps"];replays=expected_replays(steps);want={q["step"]:q for q in replays}
        graph_calls+=bool(replays);expected.append(replays)
        for i,s in enumerate(steps):
            pre=any(p<q for _,p,q,n in s);dec=any(p>=q for _,p,q,n in s)
            phase="mixed" if pre and dec else "prefill" if pre else "decode"
            phases[phase]+=1;expanded+=sum(n for _,p,q,n in s)>256
            assert (i in want)==(phase=="decode")
            if i not in want:
                eager_hc+=81;eager_rows+=81*sum(n for _,p,q,n in s)
                continue
            widths[len(s)]+=1
            for _,p,q,n in s:
                coverage["graph_rows"]+=n
                coverage["competitive_graph_rows"]+=(p+n)//4>512
                coverage["graph_page_open_rows"]+=p%1088==0
                coverage["graph_competitive_boundary_rows"]+=p==2051
                coverage["max_graph_visible_groups"]=max(coverage["max_graph_visible_groups"],(p+n)//4)
    return dict(schema=1,scope="expected only; computed from accepted Eager 258 scheduler traces, not Graph observations",
                eager_report_sha256=REF_REPORT_SHA,eager_records_sha256=REF_RECORDS_SHA,
                calls=len(records),scheduler_phases=dict(phases),expected_replays=sum(widths.values()),
                expected_graph_calls=graph_calls,expected_replay_widths={str(k):v for k,v in sorted(widths.items())},
                expected_graph_coverage=dict(coverage),expanded_budget_steps=expanded,
                expected_eager_hc_calls=eager_hc,expected_eager_hc_rows=eager_rows,
                per_call_replay_sha256=[hashlib.sha256(encode(r)).hexdigest() for r in expected])
def build():
    p=BASE/"qwen4_v4_regression_plan_v1.json";r=REF/"report_records.jsonl"
    old=BASE/"qwen4_full_bi_v4_regression_v1_records.jsonl";q=REF/"report.json"
    assert sha(p)==PLAN_SHA and sha(r)==REF_RECORDS_SHA and sha(q)==REF_REPORT_SHA
    assert sha(old)==V4_RECORDS_SHA and sha(BASE/"qwen4_full_bi_v4_regression_v1.json")==V4_REPORT_SHA
    j=load(REF/"journal.json");v=load(REF/"validation.json")
    assert j["status"]=="completed" and j["report_sha256"]==REF_REPORT_SHA and j["records_sha256"]==REF_RECORDS_SHA
    assert v["gate_pass"] is True and v["prior_v4_comparison"]["output_exact"]==1162
    plan=load(p);records=rows(r);prior=rows(old)
    assert compare_v4(records,prior)["output_exact"]==1162
    assert len(records)==len(plan["calls"])==583
    calls=[]
    for i,(c,a) in enumerate(zip(plan["calls"],records)):
        assert all(c[k]==a[k] for k in c) and len(a["outputs"])==len(c["names"])
        calls.append(dict(c,archive_row=i,expected=[fingerprint(o) for o in a["outputs"]]))
    assert sum(len(c["names"]) for c in calls)==1162
    result=dict(schema=1,eager_plan_sha256=PLAN_SHA,eager_records_sha256=REF_RECORDS_SHA,prompts=plan["prompts"],calls=calls)
    cov=compute_coverage(records)
    assert cov["scheduler_phases"]=={"prefill":1359,"decode":5037,"mixed":760}
    assert cov["expected_replay_widths"]=={"1":2119,"2":2090,"3":71,"4":757}
    assert cov["expanded_budget_steps"]==183
    return result,cov
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("plan",type=Path);p.add_argument("expectations",type=Path);a=p.parse_args()
    x,y=build()
    for out,d in ((a.plan,x),(a.expectations,y)):
        with out.open("xb") as f:f.write(encode(d))
        print(out.name,sha(out))
    print("EXPECTED_GRAPH_REPLAYS",y["expected_replays"],y["expected_replay_widths"])
