"""Independent gate-only full Eager acceptance; retain frozen strict/V4 gates."""
import argparse,hashlib,json,sys,tempfile,re,types
from pathlib import Path
from collections import Counter
import check_qwen4_threshold_regression_v3 as prior
import build_qwen4_moe_gate_candidate as builder
ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/"benchmarks/performance-sm120/threshold-regression-v3"
ISO=ROOT/"benchmarks/performance-sm120/moe-gate-exhaustive-v1"
PROJ=ROOT/"benchmarks/performance-sm120/moe-projection-probe-v1"
WORKER=ROOT/"experiments/qwen4_moe_gate_regression_v1.py"
REF_REPORT_SHA="da8f76f4920bc3c09eeb26985a7c837258b5e33a3164da349ba49f70c42a2ef0"
REF_RECORDS_SHA="3ab5d7e5ee82ba8d4b0a04ce1ab1d55f18f78fd4cc6a6e5548c64078880f9063"
ISO_SHA="44a849bb11674f747a775b83b1ff401d102e36c32e94546c2f3be343e4d60a33"
PROJ_SHA="c4a4947124ecb14ffedbb5382db1f27a8367c749687e9b53ce3d7cc11c84a411"
PRIOR_CHECKER_SHA="7a646d88415843865a870007633e3d23ce2ac20ab968cea2a5cfdecda9b3a3b0"
sha,load,req=prior.sha,prior.load,prior.req
def expected_params(p):
    return dict(p,additional_config=dict(p["additional_config"],qwen4_sm120_bi_moe_gate=True))
def base_checker(manifest):
    # Reuse the pinned prior validator and add the single allowed config delta.
    req(sha(ROOT/"tools/check_qwen4_threshold_regression_v3.py")==PRIOR_CHECKER_SHA,"pinned strict validator")
    ns=dict(prior.base_checker.__globals__,expected_params=lambda p:expected_params(prior.expected_params(p)))
    return types.FunctionType(prior.base_checker.__code__,ns)(manifest)
def gate_routes(rows):
    total=Counter()
    for r in rows:
        t=r["trace"];n=40*len(r["steps"]);m=40*sum(x[-1] for step in r["steps"] for x in step)
        for k in ("router_gate_calls","router_gate_exact","shared_gate_calls","shared_gate_exact","route_exact"):
            req(type(t[k]) is int and t[k]==n,"actual per-call gate/route count "+k);total[k]+=t[k]
        for k in ("router_gate_rows","shared_gate_rows","route_rows"):
            req(type(t[k]) is int and t[k]==m,"actual per-row gate/route count "+k);total[k]+=t[k]
    return dict(total)
def modules_check(modules):
    expected={(l,k) for l in range(40) for k in ("router_gate","shared_gate")}
    seen={}
    for p,x in modules.items():
        m=re.fullmatch(r"language_model\.model\.layers\.(\d+)\.mlp\.(gate|shared_expert_gate)",p)
        req(m is not None,"gate module prefix")
        layer=int(m[1]);kind="router_gate" if m[2]=="gate" else "shared_gate";n=256 if kind=="router_gate" else 1
        req((layer,kind) not in seen,"duplicate gate")
        req(x["kind"]==kind and x["shape"]==[n,2048] and x["dtype"]=="torch.bfloat16" and x["contiguous"] is True,"actual loaded gate shape")
        req(x["layer_class"]==("GateLinear" if n==256 else "ReplicatedLinear") and re.fullmatch("[0-9a-f]{64}",x["weight_sha256"]),"gate identity")
        seen[layer,kind]=x["weight_sha256"]
    req(set(seen)==expected,"80 exact scoped gate identities")
    old=load(PROJ/"report.json")
    for l,r in old["loaded_layers"].items():
        req(seen[int(l),"router_gate"]==r["weights"]["router_gate"]["sha256"],"sampled router weight")
        req(seen[int(l),"shared_gate"]==r["weights"]["shared_expert_gate"]["sha256"],"sampled shared weight")
    return len(seen)
def validate(directory):
    p=directory/"report.json";records=directory/"report_records.jsonl";log=directory/"worker.log"
    j=load(directory/"journal.json");d=load(p);ref=load(REF/"report.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["completed_calls"]==583,"journal")
    req(j["identity"]==load(REF/"journal.json")["identity"]==load(ISO/"journal.json")["identity"]==load(PROJ/"journal.json")["identity"],"device")
    req(j["reference_report_sha256"]==REF_REPORT_SHA and j["isolation_report_sha256"]==ISO_SHA and j["projection_report_sha256"]==PROJ_SHA,"prerequisites")
    req(sha(REF/"report.json")==REF_REPORT_SHA and sha(REF/"report_records.jsonl")==REF_RECORDS_SHA and sha(ISO/"report.json")==ISO_SHA and sha(PROJ/"report.json")==PROJ_SHA,"reference bytes")
    req(sha(p)==j["report_sha256"] and sha(records)==j["records_sha256"] and sha(log)==j["log_sha256"],"actual bytes")
    req(d["moe_gate_worker_sha256"]==sha(WORKER) and d["threshold_worker_sha256"]==ref["threshold_worker_sha256"] and d["hc_down_worker_sha256"]==ref["hc_down_worker_sha256"],"worker")
    req(d["params"]==expected_params(ref["params"]) and d["actual_config"]==ref["actual_config"] and d["resolved_scheduler"]==ref["resolved_scheduler"],"one config delta")
    req(d["hc_down_modules"]==ref["hc_down_modules"],"HC weight identities")
    count=modules_check(d["moe_gate_modules"])
    with tempfile.TemporaryDirectory() as t:m=builder.build(Path(t)/"overlay")
    req(d["overlay"]==m["files"] and d["dependencies"]==m["dependencies"],"manifest")
    result=base_checker(m)(p,records)
    hc=prior.hc
    actual=hc.budget.v4.rows(records);previous=hc.budget.v4.rows(REF/"report_records.jsonl")
    req(all(a["steps"]==b["steps"] for a,b in zip(actual,previous)),"schedule drift")
    cross=hc.budget.compare_v4(actual,previous);routes=prior.route_counts(actual);hc_routes=hc.route_counts(actual);g=gate_routes(actual)
    req(g["router_gate_calls"]==g["shared_gate_calls"]==g["route_exact"]==286240,"all audited gate calls")
    req(g["router_gate_rows"]==g["shared_gate_rows"]==g["route_rows"]==14866000,"all audited gate rows")
    return dict(schema=1,identity=j["identity"],budget=258,manifest=m,prior_strict_comparison=cross,original_v4_gate=result,
        actual_threshold_routes=routes,actual_hc_routes=hc_routes,actual_gate_routes=g,loaded_gate_modules=count,
        report_sha256=sha(p),records_sha256=sha(records),gate_pass=result["gate_pass"] and cross["output_exact"]==1162,
        limitations=["bounded Eager258 only; numerical hooks recompute gates and same-logits routing, not timed",
        "returned Top-20 exact, not full-vocabulary or task-quality proof","same-logits routing recomputation, not archived prior per-route traces"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
