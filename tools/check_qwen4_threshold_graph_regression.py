"""Independent strict threshold HC258 Graph gate."""
import argparse,hashlib,json,sys,tempfile,inspect
from collections import Counter
from pathlib import Path
import check_qwen4_decode_graph_regression as old
import check_qwen4_hc_down_regression as eager
import build_qwen4_threshold_graph_candidate as builder
import build_qwen4_hc_down_graph_plan as plan
ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/"experiments/qwen4_threshold_graph_regression_v1.py"
PARENT=ROOT/"tools/check_qwen4_decode_graph_regression.py"
PARENT_SHA="3f2c1bc06ca6043ada4ebdf6ef4cf15eeabd3bcc428c0a352a889126d68ef7d6"
PLAN_SHA="63254ff23ad307c9e4be7f51049905906e53cc88e8db9f8c5f88f99f7e01124b"
EXPECT_SHA="cc6f91c72bdc702e128c9d236d573c99e49ab9c54a9aa4d74c9759d7c9308218"
EAGER=ROOT/"benchmarks/performance-sm120/threshold-regression-v3"
EAGER_REPORT_SHA="da8f76f4920bc3c09eeb26985a7c837258b5e33a3164da349ba49f70c42a2ef0"
EAGER_RECORDS_SHA="3ab5d7e5ee82ba8d4b0a04ce1ab1d55f18f78fd4cc6a6e5548c64078880f9063"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def validate_steps(steps,replays,expected,tr):
    # Reuse exactly the existing graph accounting, widening only the budget.
    req(sha(ROOT/"tools/check_qwen4_decode_graph_smoke.py")=="5be06bd8bd76a42fd237445fd399100440f872e7c1da73943ef6c76bd14206fe","pinned graph step validator")
    s=inspect.getsource(old.validate_steps)
    for a,b in (("0<n<=256","0<n<=258"),("total<=256","total<=258")):
        req(s.count(a)==1,"graph step validator anchor")
        s=s.replace(a,b)
    ns=dict(old.validate_steps.__globals__)
    exec(compile(s,"<graph258_steps>","exec"),ns)
    route,p,e,w,c=ns["validate_steps"](steps,replays,expected,tr)
    ids={x["step"] for x in replays}
    eager_steps=[s for i,s in enumerate(steps) if i not in ids]
    n=len(eager_steps);tokens=sum(x[-1] for s in eager_steps for x in s)
    route=route and tr.get("hc_down_calls")==81*n and tr.get("hc_down_merged")==80*n and tr.get("hc_down_final")==n and tr.get("hc_down_rows")==81*tokens
    comp=10*sum((prior+i+1)//4>512 for step in eager_steps for _,prior,_,size in step for i in range(size))
    graph_tokens=10*sum(r["tokens"] for r in replays)
    graph_comp=10*sum((prior+size)//4>512 for i,step in enumerate(steps) if i in ids for _,prior,_,size in step)
    route=route and tr.get("threshold_calls")==tr.get("canonical_calls") and tr.get("threshold_fast_rows",0)+tr.get("threshold_recovered_rows",0)==10*tokens and tr.get("threshold_recovered_rows",0)<=comp
    route=route and tr.get("graph_strict_replay_calls",0)==len(replays) and tr.get("graph_strict_fast_rows",0)+tr.get("graph_strict_recovered_rows",0)==graph_tokens and tr.get("graph_strict_recovered_rows",0)<=graph_comp
    return route,p,e,w,c

def capture_check(d,modules):
    full=[old.descriptor(i) for i in (1,2,3,4)]
    groups=d["hc_capture_groups"];req(groups and [x["retained"] for x in groups]==d["capture_observations"] and groups[-1]["retained"]==full,"actual retained capture coverage")
    for g in groups:
        es=g["events"]
        req(sorted((x["descriptor"] for x in es),key=lambda x:x["tokens"])==g["retained"],"capture events versus retained graphs")
        for ev in es:
            desc=ev["descriptor"];req(desc in full,"capture descriptor")
            req(ev["counts"]==dict(calls=81,merged=80,final=1,rows=81*desc["tokens"]),"actual captured HC route")
            req(ev["modules"]==sorted(modules),"all actual HC module identities captured")
            req(ev["strict_capture_calls"]==10 and ev["strict_capture_rows"]==10*desc["tokens"],"actual captured strict calls")
    return len(groups),sum(len(g["events"]) for g in groups)

def base_checker():
    req(sha(PARENT)==PARENT_SHA,"frozen graph validator")
    s=PARENT.read_text(encoding="utf8")
    for a,b in (
        ("PROBE_SHA=\"9685eaf34629219321ff75044aa0293024f9da53857935187b14bf35acf404df\"","PROBE_SHA=OLD_WORKER_SHA"),
        ("PLAN_SHA=\"5ddb2cfdb9ffa631c6bc35c2e99cdce9f75359ddde4187e72f4edc1a025e5f72\"","PLAN_SHA=NEW_PLAN_SHA"),
        ("V4_SHA=\"b84c1aa65162bee3fab719ab0c15f4143d2756280f96914f72199824d93289b6\"","V4_SHA=EAGER_REPORT_SHA"),
        ('path=ROOT/"benchmarks/full-model-bi/qwen4_full_bi_v4_regression_v1.json"','path=HC_EAGER/"report.json"'),
        ('import build_qwen4_bi_decode_graph_candidate as builder','builder=HC_BUILDER'),
        ('from check_qwen4_decode_graph_smoke import validate_steps','validate_steps=STEPS_VALIDATOR'),
        ('prior=load_rows(ROOT/"benchmarks/full-model-bi/qwen4_full_bi_v4_regression_v1_records.jsonl")','prior=load_rows(HC_EAGER/"report_records.jsonl")'),
        ('plan=build_plan();','plan=HC_PLAN();'),
        ('require(changed==[builder.REL],"only policy change permitted")','require(changed==[builder.REL],"only policy change permitted")'),
        ('require([fingerprint(o) for o in eager_row["outputs"]]==call["expected"],"Eager output fingerprint")',
         '''require([fingerprint(o) for o in eager_row["outputs"]]==call["expected"],"Eager output fingerprint")
        require(row["steps"]==eager_row["steps"],"exact 258 HC Eager schedule")
        require(row["graph_replays"]==REPLAYS(eager_row["steps"]),"exact actual replay list")'''),
    ):
        req(s.count(a)==1,"validator anchor "+a)
        s=s.replace(a,b)
    ns=dict(__name__="hc_graph_base_checker",__file__=str(PARENT),HC_EAGER=EAGER,HC_BUILDER=builder,
        STEPS_VALIDATOR=validate_steps,HC_PLAN=lambda:plan.build()[0],REPLAYS=plan.expected_replays,
        OLD_WORKER_SHA=old.PROBE_SHA,NEW_PLAN_SHA=PLAN_SHA,EAGER_REPORT_SHA=EAGER_REPORT_SHA)
    exec(compile(s,str(PARENT),"exec"),ns)
    return ns["validate"]

def validate(directory,performance_dir):
    import check_qwen4_threshold_performance as performance
    perf=performance.validate(performance_dir,ROOT/"artifacts/threshold-regression-v3")
    req(perf["pass_gate"] and perf==load(performance_dir/"validation.json"),"HC Eager warmed prerequisite")
    p=directory/"report.json";records=directory/"report_records.jsonl";log=directory/"worker.log"
    d=load(p);j=load(directory/"journal.json");ref=load(EAGER/"report.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["completed_calls"]==583,"journal")
    req(j["identity"]==perf["identity"]==load(EAGER/"journal.json")["identity"] and j["reference_report_sha256"]==EAGER_REPORT_SHA and j["performance_report_sha256"]==perf["candidate_report_sha256"],"prerequisites")
    req(sha(EAGER/"report.json")==EAGER_REPORT_SHA and sha(EAGER/"report_records.jsonl")==EAGER_RECORDS_SHA,"accepted Eager bytes")
    req(sha(p)==j["report_sha256"] and sha(records)==j["records_sha256"] and sha(log)==j["log_sha256"],"evidence hashes")
    req(d["strict_graph_worker_sha256"]==sha(WORKER) and d["hc_graph_worker_sha256"]=="3c8e957996736a6d22c6610201ee4980084337ad3dfe1e1828cf8e273c29493e" and d["budget_candidate"]==258 and d["resolved_scheduler"]==ref["resolved_scheduler"],"worker/config")
    req(d["hc_down_modules"]==ref["hc_down_modules"],"actual loaded HC weights")
    groups,events=capture_check(d,d["hc_down_modules"])
    plan_path=ROOT/"benchmarks/full-model-bi/qwen4_hc_down_graph258_plan_v1.json"
    cov_path=ROOT/"benchmarks/full-model-bi/qwen4_hc_down_graph258_expected_v1.json"
    req(sha(plan_path)==PLAN_SHA and sha(cov_path)==EXPECT_SHA,"frozen plan/expectations")
    planned,cov=plan.build();req(plan.encode(planned)==plan_path.read_bytes() and plan.encode(cov)==cov_path.read_bytes(),"reconstructed CPU targets")
    result=base_checker()(p,records)
    req(result["scheduler_phases"]==cov["scheduler_phases"] and result["graph_replay_steps"]==cov["expected_replays"] and result["graph_calls"]==cov["expected_graph_calls"],"actual scheduler/replay coverage")
    # JSON object keys are strings. Preserve the independently measured width
    # counts, then normalize only their representation for exact report reload.
    widths=result["replay_widths"]
    req(all(type(k) is int and k in (1,2,3,4) for k in widths),"replay width key type")
    normalized={str(k):v for k,v in widths.items()}
    req(normalized==cov["expected_replay_widths"],"actual replay widths")
    result["replay_widths"]=normalized
    req(all(result[k]==v for k,v in cov["expected_graph_coverage"].items()),"actual graph context coverage")
    actual=old.load_rows(records)
    req([hashlib.sha256(plan.encode(r["graph_replays"])).hexdigest() for r in actual]==cov["per_call_replay_sha256"],"per-call actual replay digests")
    hc_calls=sum(r["trace"].get("hc_down_calls",0) for r in actual);hc_rows=sum(r["trace"].get("hc_down_rows",0) for r in actual)
    req(hc_calls==cov["expected_eager_hc_calls"] and hc_rows==cov["expected_eager_hc_rows"],"Eager HC route totals")
    expanded=sum(sum(x[-1] for x in s)>256 for r in actual for s in r["steps"])
    req(expanded==cov["expanded_budget_steps"],"expanded budget coverage")
    cross=eager.budget.compare_v4(actual,eager.budget.v4.rows(eager.REF/"report_records.jsonl"))
    counts={k:sum(r["trace"].get(k,0) for r in actual) for k in ("threshold_calls","threshold_fast_rows","threshold_recovered_rows","graph_strict_replay_calls","graph_strict_fast_rows","graph_strict_recovered_rows")}
    req(counts["graph_strict_replay_calls"]==5037 and counts["graph_strict_fast_rows"]+counts["graph_strict_recovered_rows"]==10*cov["expected_graph_coverage"]["graph_rows"],"actual replay certificate count")
    req(counts["threshold_fast_rows"]+counts["threshold_recovered_rows"]==10*hc_rows//81,"actual eager certificate count")
    hc_ref=ROOT/"benchmarks/performance-sm120/hc-down-graph-regression-v1"
    req(sha(hc_ref/"report.json")=="e8f48c90c059e9d0e6e08963bd54e1254741f375423eac5041c4243e2c32d59d","accepted HC Graph report")
    hc_j=load(hc_ref/"journal.json");req(hc_j["status"]=="completed" and hc_j["identity"]==j["identity"] and sha(hc_ref/"report_records.jsonl")==hc_j["records_sha256"],"accepted HC Graph records")
    graph_prior=old.load_rows(hc_ref/"report_records.jsonl")
    req(all(a["steps"]==b["steps"] and a["graph_replays"]==b["graph_replays"] for a,b in zip(actual,graph_prior)),"HC Graph schedule parity")
    hc_cross=eager.budget.compare_v4(actual,graph_prior)
    return dict(schema=1,identity=j["identity"],budget=258,graph_gate=result,actual_hc_capture_groups=groups,actual_hc_capture_events=events,
        actual_threshold_routes=counts,prior_hc_graph_comparison=hc_cross,
        actual_eager_hc_calls=hc_calls,actual_eager_hc_rows=hc_rows,expanded_budget_steps=expanded,
        prior_budget258_comparison=cross,report_sha256=sha(p),records_sha256=sha(records),gate_pass=result["gate_pass"] and cross["output_exact"]==hc_cross["output_exact"]==1162,
        limitations=["capture metadata is host-observed during actual CUDA capture; actual retained status tensors read after real replay, not during capture; no timing claim",
                     "bounded exact-shape decode only; no prefill/mixed Graph or general serving guarantee","returned Top-20 only, not full vocabulary or task accuracy"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);p.add_argument("performance_dir",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:r=validate(a.directory,a.performance_dir)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID: "+str(e)+"\n")
    raw=(json.dumps(r,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if r["gate_pass"] else 2)
