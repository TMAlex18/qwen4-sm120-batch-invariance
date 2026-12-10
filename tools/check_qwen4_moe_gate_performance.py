"""Independent MoE gate warmed comparison to accepted strict Eager258."""
import argparse,hashlib,json,sys,tempfile
from collections import defaultdict
from pathlib import Path
import check_qwen4_budget258_performance as budget
import check_qwen4_moe_gate_regression as reg
import build_qwen4_moe_gate_candidate as builder
ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/"benchmarks/performance-sm120/threshold-performance-v1"
WORKER=ROOT/"experiments/qwen4_moe_gate_performance_v1.py"
REF_SHA="b5c872722ea5913e4cedce428840160c67796d332c8a0394bcc9e1c44bdbdd77"
base=budget.base
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def validate(directory,regression_dir):
    regression=reg.validate(regression_dir)
    req(regression["gate_pass"] and regression==load(regression_dir/"validation.json"),"numerical prerequisite")
    p=directory/"bi_eager.json";log=directory/"bi_eager.log";j=load(directory/"journal.json");d=load(p)
    req(j["schema"]==1 and j["status"]=="completed" and j["identity"]==regression["identity"] and j["regression_report_sha256"]==regression["report_sha256"],"journal")
    row=j["run"];req(row["returncode"]==0 and row["status"]=="completed" and row["completed_timed"]==70,"worker completion")
    req(sha(p)==row["report_sha256"] and sha(log)==row["log_sha256"],"journal hashes")
    ref=load(REF/"bi_eager.json");req(sha(REF/"bi_eager.json")==REF_SHA==load(REF/"journal.json")["run"]["report_sha256"],"reference report")
    req(d["schema"]==1 and d["status"]=="completed" and d["mode"]=="bi_eager" and "error" not in d,"report")
    req(d["moe_gate_performance_worker_sha256"]==sha(WORKER) and d["threshold_performance_worker_sha256"]==ref["threshold_performance_worker_sha256"] and d["hc_down_performance_worker_sha256"]==ref["hc_down_performance_worker_sha256"] and d["budget_candidate"]==258,"worker")
    for k in ("probe_sha256","plan_sha256","checkpoint_revision","metric_sources","device","torch","cuda","global_bi","cpu_threads","resolved_scheduler","actual_config","budget_worker_sha256"):
        req(d[k]==ref[k],"reference drift "+k)
    req(d["params"]==reg.expected_params(ref["params"]) and d["installed_source_unchanged"] is True and d["imports_verified"] is True and d["global_bi"] is True,"configuration/source")
    with tempfile.TemporaryDirectory() as t:m=builder.build(Path(t)/"overlay")
    req(d["reference_overlay"]==m["files"] and d["dependencies"]==m["dependencies"] and m==regression["manifest"],"manifest")
    req(not d["captures"] and base.finite(d["load_seconds"],True),"Eager/load")
    plan=base.build();req(hashlib.sha256(base.encode(plan)).hexdigest()==base.PLAN_SHA,"plan identity")
    req(d["completed_timed"]==70 and len(d["warmups"])==28 and len(d["samples"])==70,"sample counts")
    refs=budget.expected_outputs(ref);seen=set();fails=[];exact=total=0;timed=defaultdict(list);audit_counts={};threshold_audits={};gate_audits={}
    def check(s,p,audited):
        nonlocal exact,total
        if audited:
            ref_step=next(w for w in ref["warmups"] if w["repeat"]==0 and w["profile"]==p["name"])
            req(s["steps"]==ref_step["steps"] and s["replays"]==[],"exact scheduler trace")
            steps=len(s["steps"]);tokens=sum(r[-1] for step in s["steps"] for r in step)
            req(s["hc_down_route"]==dict(calls=81*steps,merged=80*steps,final=steps,rows=81*tokens),"actual HC down route")
            audit_counts[p["name"]]=s["hc_down_route"]
            t=s["threshold_route"]
            req(set(t)=={"calls","rows","fast_rows","recovered_rows"} and all(type(v) is int and v>=0 for v in t.values()),"threshold audit schema")
            competitive=10*sum((prior+i+1)//4>512 for step in s["steps"] for _,prior,_,n in step for i in range(n))
            req(t["calls"]>0 and t["rows"]==10*tokens==t["fast_rows"]+t["recovered_rows"] and t["recovered_rows"]<=competitive,"actual threshold route")
            threshold_audits[p["name"]]=t
            g=s["moe_gate_route"]
            expected={k+suffix:(40*steps if suffix=="_calls" else 40*tokens) for k in ("router_gate","shared_gate","route") for suffix in ("_calls","_rows")}
            req(g==expected and all(type(v) is int for v in g.values()),"actual gate and route audit")
            gate_audits[p["name"]]=g
            raw={k:v for k,v in s.items() if k not in ("steps","replays","hc_down_route","threshold_route","moe_gate_route")}
        else:
            req(not any(k in s for k in ("hc_down_route","threshold_route","moe_gate_route","steps","replays")),"unexpected timed instrumentation")
            raw=s
        base.sample_check(raw,p,plan,False,"bi_eager")
        for r in s["requests"]:
            key=(r["name"],r["generated_tokens"]);req(key in refs,"output group");seen.add(key);total+=1
            if tuple(r["ids"])==refs[key]:exact+=1
            else:fails.append(list(key))
    for j0,s in enumerate(d["warmups"]):
        rep,i=divmod(j0,14);p0=plan["profiles"][i];req(s["repeat"]==rep,"warmup order");check(s,p0,rep==0)
    for j0,s in enumerate(d["samples"]):
        rnd,pos=divmod(j0,14);p0=plan["profiles"][plan["orders"][rnd][pos]]
        req(s["round"]==rnd and s["order"]==pos,"timed order");check(s,p0,False);timed[p0["name"]].append(s)
    req(seen==set(refs) and total==217 and len(audit_counts)==14,"coverage")
    req([t["phase"] for t in d["telemetry"]]==["before_load","after_load"]+[q for _ in range(5) for q in ("round_start","round_end")],"telemetry")
    req(all("RTX PRO 6000" in t["gpu"]["name"] for t in d["telemetry"]),"GPU")
    lines=log.read_text(encoding="utf8",errors="replace").splitlines()
    start=[i for i,l in enumerate(lines) if l.startswith("PERF_WARM bi_eager 1 ")]
    end=[i for i,l in enumerate(lines) if l.startswith("PERF_TIMED bi_eager ")]
    req(len(start)==14 and len(end)==70 and start[-1]<end[0],"log coverage")
    warnings=[l for l in lines[start[-1]+1:end[-1]+1] if "JIT compilation during inference" in l]
    metrics={k:base.aggregate(v) for k,v in timed.items()}
    old=load(REF/"validation.json")["profile_metrics"]
    ratios={k:{metric:v[metric]["median"]/old[k][metric]["median"] for metric in ("wall_seconds","output_tps","input_tps_e2e","ttft_ms","tpot_ms") if v[metric] is not None} for k,v in metrics.items()}
    return dict(schema=1,identity=regression["identity"],reference_report_sha256=REF_SHA,regression_report_sha256=regression["report_sha256"],
        candidate_report_sha256=sha(directory/"bi_eager.json"),profile_metrics=metrics,ratios_candidate_over_reference=ratios,actual_hc_routes=audit_counts,actual_threshold_routes=threshold_audits,actual_gate_routes=gate_audits,
        sequence_comparisons=total,exact_sequences=exact,groups=len(seen),exact_groups=len(seen-{tuple(x) for x in fails}),divergent_groups=[list(x) for x in sorted({tuple(x) for x in fails})],
        timed_jit_warnings=len(warnings),warnings=warnings[:10],telemetry=d["telemetry"],load_seconds=d["load_seconds"],
        pass_gate=not fails and not warnings,
        limitations=["same physical GPU/boot, noncontemporaneous reference; thermal and clock drift possible",
                     "whole-engine performance; five repetitions per profile; not a causal kernel or tail latency claim",
                     "MoE gate-only Eager258; no Graph timing; first-warmup actual gate/route counters only, no numerical recomputation in timed trials"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("regression_dir",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:r=validate(a.directory,a.regression_dir)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID: "+str(e)+"\n")
    raw=(json.dumps(r,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if r["pass_gate"] else 2)
