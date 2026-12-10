"""Validate strict threshold Graph 258 against strict Eager and accepted HC Graph."""
import argparse,hashlib,json,sys,tempfile
from collections import Counter,defaultdict
from pathlib import Path
import check_qwen4_threshold_graph_regression as graph
import check_qwen4_threshold_performance as eager
import build_qwen4_threshold_graph_candidate as builder
from build_qwen4_hc_down_graph_plan import expected_replays
ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/"experiments/qwen4_threshold_graph_performance_v1.py"
base=eager.base
HC_GRAPH_REF=ROOT/"benchmarks/performance-sm120/hc-down-graph-performance-v1"
HC_GRAPH_SHA="24b9f919f731db95787f337c4e924a30c25dd478526794d715801775e9392d02"
HC_GRAPH_VAL_SHA="4255e01ef4593b74d58eecdc4c81f4c9a186bdf953966a68c09893561a0f9258"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def audit(s,ref):
    req(s["steps"]==ref["steps"] and s["replays"]==expected_replays(ref["steps"]),"actual Graph replay trace")
    # Performance parent uses 'replays', while full regression uses 'graph_replays'.
    req("replays" in s and "graph_replays" not in s,"performance replay schema")
    ids={r["step"] for r in s["replays"]}
    steps=[x for i,x in enumerate(s["steps"]) if i not in ids]
    n=len(steps);tokens=sum(x[-1] for step in steps for x in step)
    req(s["hc_down_route"]==dict(calls=81*n,merged=80*n,final=n,rows=81*tokens),"actual Eager HC route")
    tr=s["threshold_route"]
    req(set(tr)=={"calls","rows","fast_rows","recovered_rows"} and all(type(v) is int and v>=0 for v in tr.values()),"strict audit schema")
    competitive=10*sum((prior+i+1)//4>512 for step in steps for _,prior,_,size in step for i in range(size))
    req(tr["calls"]>0 and tr["rows"]==tr["fast_rows"]+tr["recovered_rows"]==10*tokens and tr["recovered_rows"]<=competitive,"actual eager strict rows")
    return dict(eager_hc=s["hc_down_route"],eager_threshold=tr,replay_steps=len(ids),
                replay_widths={str(k):v for k,v in sorted(Counter(r["tokens"] for r in s["replays"]).items())})
def validate(directory,regression_dir,eager_dir):
    reg=graph.validate(regression_dir,eager_dir)
    req(reg["gate_pass"] and reg==load(regression_dir/"validation.json"),"Graph numerical prerequisite")
    er=eager.validate(eager_dir,ROOT/"artifacts/threshold-regression-v3")
    req(er["pass_gate"] and er==load(eager_dir/"validation.json") and er["identity"]==reg["identity"],"Eager prerequisite")
    p=directory/"bi_graph.json";log=directory/"bi_graph.log";j=load(directory/"journal.json");d=load(p)
    req(j["schema"]==1 and j["status"]=="completed" and j["identity"]==reg["identity"] and j["budget"]==258,"journal")
    req(j["graph_regression_report_sha256"]==reg["report_sha256"] and j["eager_performance_report_sha256"]==er["candidate_report_sha256"],"prerequisite digests")
    row=j["run"];req(row["returncode"]==0 and row["status"]=="completed" and row["completed_timed"]==70,"worker completion")
    req(sha(p)==row["report_sha256"] and sha(log)==row["log_sha256"],"journal hashes")
    ref=load(eager_dir/"bi_eager.json");req(sha(eager_dir/"bi_eager.json")==er["candidate_report_sha256"],"Eager reference hash")
    req(d["schema"]==1 and d["status"]=="completed" and d["mode"]=="bi_graph" and "error" not in d,"report")
    req(d["threshold_graph_performance_worker_sha256"]==sha(WORKER) and d["budget_candidate"]==258,"worker")
    for k in ("probe_sha256","plan_sha256","checkpoint_revision","metric_sources","device","torch","cuda","global_bi","cpu_threads","resolved_scheduler","budget_worker_sha256","hc_down_performance_worker_sha256","threshold_performance_worker_sha256"):
        req(d[k]==ref[k],"reference drift "+k)
    params=dict(ref["params"],enforce_eager=False,compilation_config={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4]})
    params["additional_config"]=dict(params["additional_config"],qwen4_sm120_bi_decode_graph=True)
    req(d["params"]==params,"parameter delta")
    actual=dict(ref["actual_config"],graph="FULL_DECODE_ONLY",compilation_mode=0,breakable_graph=False,decode_capture_sizes=[1,2,3,4],prefill_capture_sizes=[])
    req(d["actual_config"]==actual,"resolved config delta")
    req(d["installed_source_unchanged"] is True and d["imports_verified"] is True and d["global_bi"] is True,"sources")
    with tempfile.TemporaryDirectory() as t:m=builder.build(Path(t)/"overlay")
    req(d["reference_overlay"]==m["files"] and d["dependencies"]==m["dependencies"],"manifest")
    full=[graph.old.descriptor(i) for i in (1,2,3,4)]
    req(d["captures"] and d["captures"][-1]==full and all(x and all(y in full for y in x) for x in d["captures"]),"actual capture descriptors")
    plan=base.build();req(hashlib.sha256(base.encode(plan)).hexdigest()==base.PLAN_SHA,"plan identity")
    req(d["completed_timed"]==70 and len(d["warmups"])==28 and len(d["samples"])==70,"sample counts")
    req(base.finite(d["load_seconds"],True),"load duration")
    refs=eager.budget.expected_outputs(ref);seen=set();fails=[];exact=total=0;timed=defaultdict(list);audits={}
    def check(s,p,audited):
        nonlocal exact,total
        if audited:
            old=next(w for w in ref["warmups"] if w["repeat"]==0 and w["profile"]==p["name"])
            audits[p["name"]]=audit(s,old)
            raw={k:v for k,v in s.items() if k not in ("steps","replays","hc_down_route","threshold_route")}
        else:
            req(not any(k in s for k in ("hc_down_route","threshold_route","replays","steps")),"unexpected timed instrumentation")
            raw=s
        base.sample_check(raw,p,plan,False,"bi_graph")
        for r in s["requests"]:
            key=(r["name"],r["generated_tokens"]);req(key in refs,"output group");seen.add(key);total+=1
            if tuple(r["ids"])==refs[key]:exact+=1
            else:fails.append(list(key))
    for i,s in enumerate(d["warmups"]):
        rep,k=divmod(i,14);p0=plan["profiles"][k];req(s["repeat"]==rep,"warmup order");check(s,p0,rep==0)
    for i,s in enumerate(d["samples"]):
        rnd,pos=divmod(i,14);p0=plan["profiles"][plan["orders"][rnd][pos]]
        req(s["round"]==rnd and s["order"]==pos,"timed order");check(s,p0,False);timed[p0["name"]].append(s)
    req(seen==set(refs) and total==217 and len(audits)==14 and any(x["replay_steps"] for x in audits.values()),"coverage")
    req([t["phase"] for t in d["telemetry"]]==["before_load","after_load"]+[q for _ in range(5) for q in ("round_start","round_end")],"telemetry")
    req(all("RTX PRO 6000" in t["gpu"]["name"] for t in d["telemetry"]),"GPU")
    lines=log.read_text(encoding="utf8",errors="replace").splitlines()
    start=[i for i,l in enumerate(lines) if l.startswith("PERF_WARM bi_graph 1 ")]
    end=[i for i,l in enumerate(lines) if l.startswith("PERF_TIMED bi_graph ")]
    req(len(start)==14 and len(end)==70 and start[-1]<end[0],"log coverage")
    warnings=[l for l in lines[start[-1]+1:end[-1]+1] if "JIT compilation during inference" in l]
    metrics={k:base.aggregate(v) for k,v in timed.items()}
    req(sha(HC_GRAPH_REF/"bi_graph.json")==HC_GRAPH_SHA==load(HC_GRAPH_REF/"journal.json")["run"]["report_sha256"],"accepted HC Graph report")
    req(sha(HC_GRAPH_REF/"validation.json")==HC_GRAPH_VAL_SHA,"accepted HC Graph summary")
    hc=load(HC_GRAPH_REF/"validation.json")
    req(hc["pass_gate"] and hc["identity"]==reg["identity"] and hc["candidate_report_sha256"]==HC_GRAPH_SHA,"HC Graph identity")
    hc_raw=load(HC_GRAPH_REF/"bi_graph.json")
    req(eager.budget.expected_outputs(hc_raw)==refs,"HC Graph output groups")
    req(all(audits[k]["replay_steps"]==hc["route_audits"][k]["replay_steps"] and audits[k]["replay_widths"]==hc["route_audits"][k]["replay_widths"] for k in audits),"HC Graph replay parity")
    old=er["profile_metrics"]
    ratios={k:{metric:v[metric]["median"]/old[k][metric]["median"] for metric in ("wall_seconds","output_tps","input_tps_e2e","ttft_ms","tpot_ms") if v[metric] is not None} for k,v in metrics.items()}
    hc_metrics=hc["profile_metrics"]
    hc_ratios={k:{metric:v[metric]["median"]/hc_metrics[k][metric]["median"] for metric in ("wall_seconds","output_tps","input_tps_e2e","ttft_ms","tpot_ms") if v[metric] is not None} for k,v in metrics.items()}
    return dict(schema=1,identity=reg["identity"],hc_graph_reference_sha256=HC_GRAPH_SHA,ratios_graph_over_hc_graph=hc_ratios,eager_performance_report_sha256=er["candidate_report_sha256"],
        graph_regression_report_sha256=reg["report_sha256"],candidate_report_sha256=sha(p),
        profile_metrics=metrics,ratios_graph_over_eager=ratios,route_audits=audits,
        sequence_comparisons=total,exact_sequences=exact,groups=len(seen),exact_groups=len(seen-{tuple(x) for x in fails}),
        divergent_groups=[list(x) for x in sorted({tuple(x) for x in fails})],timed_jit_warnings=len(warnings),warnings=warnings[:10],
        telemetry=d["telemetry"],load_seconds=d["load_seconds"],pass_gate=not fails and not warnings,
        limitations=["same physical GPU/boot, sequential noncontemporaneous arms; thermal and clock drift possible",
            "five repetitions per profile, not causal kernel or tail latency claims","exact-shape decode-only Graph; no prefill/mixed capture; certificate reads only in numerical regression, no retained diagnostic buffers or reads during warmed graph capture/replay"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);p.add_argument("regression_dir",type=Path);p.add_argument("eager_dir",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:r=validate(a.directory,a.regression_dir,a.eager_dir)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID: "+str(e)+"\n")
    raw=(json.dumps(r,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if r["pass_gate"] else 2)
