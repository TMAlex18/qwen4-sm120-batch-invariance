"""Independent strict threshold Eager regression: exact HC parity and actual route counts."""
import argparse,hashlib,json,sys,tempfile
from pathlib import Path
import check_qwen4_hc_down_regression as hc
import build_qwen4_threshold_candidate_v2 as builder
ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/"benchmarks/performance-sm120/hc-down-regression-v1"
JOINT=ROOT/"benchmarks/qsa-indexer-sm120/threshold-joint-probe-v1"
PERF=ROOT/"benchmarks/qsa-indexer-sm120/threshold-strict-benchmark-v1"
WORKER=ROOT/"experiments/qwen4_threshold_regression_v3.py"
REF_REPORT_SHA="f6a736a336481a9051a7e365cdab7a39aa84eac01461777c12f415e0b1abf816"
REF_RECORDS_SHA="264679a56a5e41452319bb6d99f73d8d8e23168bc5df1eee565da2d2ee857cec"
JOINT_SHA="18315a096eff1b285e5d46e5964d4dedf86fafc68b0fc04842aaf2406c9ec0d2"
PERF_SHA="c10202be3031b3e5321be718c7ff89f269ad62b75a99c4e6d49108c670fdb513"
sha=hc.sha
load=hc.load
req=hc.req
def expected_params(ref):
    return dict(ref,additional_config=dict(ref["additional_config"],qwen4_sm120_bi_threshold=True))
def base_checker(manifest):
    req(sha(hc.budget.PARENT)==hc.budget.PARENT_SHA,"original validator hash")
    s=hc.budget.PARENT.read_text(encoding="utf8")
    for a,b in (
        ("0<n<=256","0<n<=258"),
        ("total<=256","total<=258"),
        ("    old=load(v4s)",'''    old=load(v4s)
    old["params"]=EXPECTED_PARAMS(dict(old["params"],max_num_batched_tokens=258))
    old["actual_config"]=dict(old["actual_config"],max_num_batched_tokens=258)
    old["overlay"]=NEW_MANIFEST["files"]
    old["dependencies"]=NEW_MANIFEST["dependencies"]'''),
        ("manifest=builder.build(Path(tmp)/\"overlay\")","manifest=NEW_MANIFEST"),
    ):
        req(s.count(a)==1,"validator anchor")
        s=s.replace(a,b)
    ns=dict(__name__="threshold_base_checker",__file__=str(hc.budget.PARENT),NEW_MANIFEST=manifest,
            EXPECTED_PARAMS=lambda p:expected_params(hc.expected_params(p)))
    exec(compile(s,str(hc.budget.PARENT),"exec"),ns)
    return ns["validate"]
def route_counts(rows):
    fast=recovered=calls=0
    for r in rows:
        t=r["trace"];n=10*sum(q[-1] for step in r["steps"] for q in step)
        req(t["threshold_calls"]==t["canonical_calls"] and t.get("legacy_canonical_calls",0)==0,"actual selector dispatch")
        req(t.get("threshold_fast_rows",0)+t.get("threshold_recovered_rows",0)==t["canonical_rows"]==n,"actual selector row count")
        req(0<=t.get("threshold_recovered_rows",0)<=t.get("competitive_rows",0),"recovery coverage")
        fast+=t.get("threshold_fast_rows",0);recovered+=t.get("threshold_recovered_rows",0);calls+=t["threshold_calls"]
    return dict(calls=calls,fast_rows=fast,recovered_rows=recovered,total_rows=fast+recovered)
def validate(directory):
    p=directory/"report.json";records=directory/"report_records.jsonl";log=directory/"worker.log"
    j=load(directory/"journal.json");d=load(p);ref=load(REF/"report.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["completed_calls"]==583,"journal")
    req(j["identity"]==load(REF/"journal.json")["identity"]==load(JOINT/"journal.json")["identity"]==load(PERF/"journal.json")["identity"],"device")
    req(j["reference_report_sha256"]==REF_REPORT_SHA and j["isolation_report_sha256"]==JOINT_SHA and j["performance_report_sha256"]==PERF_SHA,"prerequisites")
    req(sha(REF/"report.json")==REF_REPORT_SHA and sha(REF/"report_records.jsonl")==REF_RECORDS_SHA and sha(JOINT/"report.json")==JOINT_SHA and sha(PERF/"report.json")==PERF_SHA,"reference digests")
    req(sha(p)==j["report_sha256"] and sha(records)==j["records_sha256"] and sha(log)==j["log_sha256"],"evidence hashes")
    req(d["threshold_worker_sha256"]==sha(WORKER) and d["budget_candidate"]==258 and d["hc_down_worker_sha256"]==ref["hc_down_worker_sha256"],"worker")
    req(d["params"]==expected_params(ref["params"]) and d["actual_config"]==ref["actual_config"] and d["resolved_scheduler"]==ref["resolved_scheduler"],"configuration delta")
    req(d["hc_down_modules"]==ref["hc_down_modules"],"loaded HC weights")
    with tempfile.TemporaryDirectory() as t:m=builder.build(Path(t)/"overlay")
    req(d["overlay"]==m["files"] and d["dependencies"]==m["dependencies"],"manifest")
    result=base_checker(m)(p,records)
    actual=hc.budget.v4.rows(records);previous=hc.budget.v4.rows(REF/"report_records.jsonl")
    req(all(a["steps"]==b["steps"] for a,b in zip(actual,previous)),"scheduler drift")
    cross=hc.budget.compare_v4(actual,previous)
    routes=route_counts(actual);hc_routes=hc.route_counts(actual)
    return dict(schema=1,identity=j["identity"],budget=258,manifest=m,prior_hc_comparison=cross,original_v4_gate=result,
        actual_threshold_routes=routes,actual_hc_routes=hc_routes,report_sha256=sha(p),records_sha256=sha(records),
        gate_pass=result["gate_pass"] and cross["output_exact"]==1162,
        limitations=["Eager 258 only; no Graph change or timed performance evidence","returned Top-20 and exact sampled schedule, not full-vocabulary equivalence or task accuracy","invalid valid score/geometry aborts CUDA context"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args();d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
