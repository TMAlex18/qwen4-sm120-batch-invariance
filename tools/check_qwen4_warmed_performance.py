"""Validate and summarize warmed whole-system benchmark reports.

Use only complete reports for performance ratios. Route audits are untimed;
median per-trial throughput and request-level latency are distinct statistics.
"""
import argparse
from collections import Counter,defaultdict
import hashlib,json,math,statistics,sys,tempfile
from pathlib import Path
from build_qwen4_performance_plan import build,encode,MODES
import build_qwen4_bi_long_candidate as v4
import build_qwen4_bi_decode_graph_candidate as v5

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="0794876fe12ee0e59d4487c6997f16cbfd5b1ccb132a2e907c1bb57e381174fd"
PLAN_SHA="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56"
REVISION="849378c8db0d4537b7c6731738147378729d8920"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def finite(x,positive=False):
    return type(x) in (float,int) and math.isfinite(x) and (x>0 if positive else x>=0)
def desc(n):return dict(mode="FULL",tokens=n,requests=n,uniform=1,ubatches=1)
def audit(sample,lengths,g,mode):
    state={};phases=Counter();want=[];max_visible=0
    steps=sample["steps"];replays=sample["replays"]
    require(bool(steps),"empty schedule")
    for i,step in enumerate(steps):
        seen=set();total=0;pre=dec=False
        require(1<=len(step)<=4,"step width")
        for row in step:
            require(len(row)==4 and all(type(x) is int for x in row),"schedule row")
            rid,p,q,n=row
            require(rid>=0 and rid not in seen and 0<=p<16384 and 0<q<=16384 and 0<n<=256 and p+n<=16384,"schedule range")
            seen.add(rid);total+=n
            if rid not in state:require(rid==len(state) and p==0,"initial state")
            else:require(state[rid]==(q,p),"state continuity")
            if p<q:
                pre=True;require(p+n<=q,"prefill overrun")
                if mode!="off_eager":
                    require(p%64==0 and (not p or n!=1),"BI prefill alignment")
                    if p+n<q:require(n%64==0 and q-p-n>=2,"BI nonfinal chunk")
            else:dec=True;require(n==1,"decode length")
            state[rid]=(q,p+n);max_visible=max(max_visible,(p+n)//4)
        require(total<=256,"step budget")
        phase="mixed" if pre and dec else "prefill" if pre else "decode";phases[phase]+=1
        if phase=="decode" and mode=="bi_graph":want.append(dict(step=i,**desc(len(step))))
    require(Counter(state.values())==Counter((n,n+g-1) for n in lengths),"final schedule state")
    require(replays==want,"actual graph replay coverage")
    return dict(phases=dict(phases),replay_steps=len(replays),max_visible_groups=max_visible)

def sample_check(s,p,plan,audited,mode):
    names=p["prompts"];g=p["output_tokens"];lengths=[len(plan["prompts"][k]) for k in names]
    require(s["profile"]==p["name"] and finite(s["elapsed_seconds"],True),"sample identity/time")
    require(s["input_tokens"]==sum(lengths) and s["output_tokens"]==len(names)*g,"token totals")
    require(len(s["requests"])==len(names),"request count")
    for r,k,n in zip(s["requests"],names,lengths):
        require((r["name"],r["prompt_tokens"],r["generated_tokens"],r["finish"],r["preemptions"])==(k,n,g,"length",0),"request identity")
        require(r["cached_tokens"] in (None,0) and len(r["ids"])==g and all(type(t) is int and t>=0 for t in r["ids"]),"request outputs")
        require(all(finite(r[x]) for x in ("ttft_seconds","decode_seconds","queue_seconds","prefill_seconds")) and r["ttft_seconds"]>0,"request timing")
        require(r["decode_seconds"]>0 if g>1 else r["decode_seconds"]==0,"decode timing")
    if audited:return audit(s,lengths,g,mode)
    require("steps" not in s and "replays" not in s,"unexpected timed audit hooks")
    return None

def stats(xs):
    return dict(n=len(xs),median=statistics.median(xs),min=min(xs),max=max(xs))
def aggregate(samples):
    req=[r for s in samples for r in s["requests"]]
    d=dict(wall_seconds=stats([s["elapsed_seconds"] for s in samples]),
        output_tps=stats([s["output_tokens"]/s["elapsed_seconds"] for s in samples]),
        input_tps_e2e=stats([s["input_tokens"]/s["elapsed_seconds"] for s in samples]),
        total_tps=stats([(s["input_tokens"]+s["output_tokens"])/s["elapsed_seconds"] for s in samples]),
        ttft_ms=stats([r["ttft_seconds"]*1000 for r in req]))
    tp=[r["decode_seconds"]*1000/(r["generated_tokens"]-1) for r in req if r["generated_tokens"]>1]
    d["tpot_ms"]=stats(tp) if tp else None
    return d

def validate(path,plan,mode,manifest,log_path=None):
    d=json.loads(path.read_bytes())
    require(d["schema"]==1 and d["mode"]==mode and d["status"]=="completed" and "error" not in d,"incomplete/wrong mode")
    require(d["probe_sha256"]==PROBE_SHA and d["plan_sha256"]==PLAN_SHA and d["checkpoint_revision"]==REVISION,"source/plan identity")
    require(d["reference_overlay"]==manifest["files"] and d["dependencies"]==manifest["dependencies"],"overlay manifest")
    require(d["installed_source_unchanged"] is True and d["imports_verified"] is True and "RTX PRO 6000" in d["device"],"source or hardware check")
    require(d["global_bi"] is (mode!="off_eager") and finite(d["load_seconds"],True),"mode/load")
    graph=mode=="bi_graph";bi=mode!="off_eager"
    old=json.loads((ROOT/"benchmarks/full-model-bi/qwen4_full_bi_v4_regression_v1.json").read_bytes())
    params=dict(old["params"])
    params["enforce_eager"]=not graph
    params["additional_config"]={"gdn_prefill_backend":"triton"}
    if bi:params["additional_config"].update(qwen4_sm120_bi=True,qwen4_sm120_bi_long_context=True)
    if graph:
        params["additional_config"]["qwen4_sm120_bi_decode_graph"]=True
        params["compilation_config"]={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","prefill_cudagraph_capture_token_sizes":[],
            "decode_cudagraph_capture_request_sizes":[1,2,3,4]}
    require(d["params"]==params,"explicit parameters differ from V4 reference")
    a=d["actual_config"]
    for k,val in dict(architecture=old["actual_config"]["architecture"],text_config=old["actual_config"]["text_config"],
        max_model_len=16384,moe_backend=old["actual_config"]["moe_backend"],gdn_prefill_backend="triton",
        graph="FULL_DECODE_ONLY" if graph else "NONE",compilation_mode=0,breakable_graph=False,max_num_seqs=4,
        max_num_batched_tokens=256,long_prefill_token_threshold=128,async_scheduling=False,prefix_caching=False,
        speculative_config=None,mamba_cache_dtype="bfloat16",mamba_ssm_cache_dtype="float32",indexer_kv_dtype="fp8",cache_dtype="bfloat16").items():
        require(a[k]==val,"actual configuration "+k)
    if graph:
        require(a["decode_capture_sizes"]==[1,2,3,4] and a["prefill_capture_sizes"]==[] and
            bool(d["captures"]) and d["captures"][-1]==[desc(i) for i in range(1,5)],"graph capture")
    else:require(not d["captures"],"unexpected graph capture")
    require(d["completed_timed"]==len(d["samples"])==70 and len(d["warmups"])==28,"sample count")
    audit_rows={};timed=defaultdict(list);outputs=defaultdict(list)
    def remember(s,p):
        for r in s["requests"]:outputs[(r["name"],p["output_tokens"])].append(tuple(r["ids"]))
    for j,s in enumerate(d["warmups"]):
        rep,idx=divmod(j,14);p=plan["profiles"][idx]
        require(s["repeat"]==rep,"warmup order")
        arow=sample_check(s,p,plan,rep==0,mode);remember(s,p)
        if arow is not None:audit_rows[p["name"]]=arow
    for j,s in enumerate(d["samples"]):
        rnd,pos=divmod(j,14);p=plan["profiles"][plan["orders"][rnd][pos]]
        require(s["round"]==rnd and s["order"]==pos,"randomized trial order")
        sample_check(s,p,plan,False,mode);timed[p["name"]].append(s);remember(s,p)
    require(len(d["telemetry"])==12,"telemetry coverage")
    expected=["before_load","after_load"]+[p for _ in range(5) for p in ("round_start","round_end")]
    require([t["phase"] for t in d["telemetry"]]==expected,"telemetry order")
    require(all("RTX PRO 6000" in t["gpu"]["name"] for t in d["telemetry"]),"telemetry device")
    repeat=dict(groups=len(outputs),exact_groups=sum(len(set(v))==1 for v in outputs.values()),
        divergent_groups=[list(k) for k,v in outputs.items() if len(set(v))!=1])
    if graph:require(sum(x["replay_steps"] for x in audit_rows.values())>0,"no actual graph replay")
    log_summary=None
    if log_path is not None and log_path.exists():
        lines=log_path.read_text(encoding="utf-8",errors="replace").splitlines()
        starts=[i for i,l in enumerate(lines) if l.startswith("PERF_WARM "+mode+" 1 ")]
        ends=[i for i,l in enumerate(lines) if l.startswith("PERF_TIMED "+mode+" ")]
        require(len(starts)==14 and len(ends)==70 and starts[-1]<ends[0],"timing log coverage")
        region=lines[starts[-1]+1:ends[-1]+1]
        warnings=[l for l in region if "JIT compilation during inference" in l]
        log_summary=dict(sha256=sha(log_path),timed_jit_warnings=len(warnings),warnings=warnings[:10])
    result=dict(mode=mode,load_seconds=d["load_seconds"],profile_metrics={k:aggregate(v) for k,v in timed.items()},
        route_audits=audit_rows,repeatability=repeat,telemetry=d["telemetry"],log_check=log_summary)
    return result,{k:v[0] for k,v in outputs.items()}

def main(directory):
    plan=build();require(hashlib.sha256(encode(plan)).hexdigest()==PLAN_SHA,"reconstructed workload")
    status_path=directory/"supervisor.json";status=json.loads(status_path.read_bytes())
    require(status["status"]=="completed" and status["mode_order"]==MODES,"incomplete supervisor")
    require([r["mode"] for r in status["runs"]]==MODES,"mode order")
    manifests={}
    with tempfile.TemporaryDirectory() as tmp:
        manifests[4]=v4.build(Path(tmp)/"v4");manifests[5]=v5.build(Path(tmp)/"v5")
    reports={};outputs={}
    for row in status["runs"]:
        mode=row["mode"];p=directory/(mode+".json")
        require(row["status"]=="completed" and row["returncode"]==0 and row["completed_timed"]==70 and sha(p)==row["report_sha256"],"supervisor report integrity")
        reports[mode],outputs[mode]=validate(p,plan,mode,manifests[5 if mode=="bi_graph" else 4],directory/(mode+".log"))
    require(all(set(outputs[m])==set(outputs["bi_eager"]) for m in MODES),"prompt-output coverage")
    cross=dict(groups=len(outputs["bi_eager"]),graph_vs_eager_exact=sum(outputs["bi_eager"][k]==outputs["bi_graph"][k] for k in outputs["bi_eager"]),
        off_vs_bi_exact=sum(outputs["bi_eager"][k]==outputs["off_eager"][k] for k in outputs["bi_eager"]))
    ratios={}
    for p in plan["profiles"]:
        name=p["name"];off,bi,graph=(reports[m]["profile_metrics"][name] for m in MODES)
        ratios[name]=dict(bi_wall_over_off=bi["wall_seconds"]["median"]/off["wall_seconds"]["median"],
            graph_wall_over_bi=graph["wall_seconds"]["median"]/bi["wall_seconds"]["median"],
            bi_output_tps_over_off=bi["output_tps"]["median"]/off["output_tps"]["median"],
            graph_output_tps_over_bi=graph["output_tps"]["median"]/bi["output_tps"]["median"])
        if bi["tpot_ms"] is not None:ratios[name]["graph_tpot_over_bi"]=graph["tpot_ms"]["median"]/bi["tpot_ms"]["median"]
    parity=cross["graph_vs_eager_exact"]==cross["groups"] and all(reports[m]["repeatability"]["exact_groups"]==cross["groups"] for m in ("bi_eager","bi_graph"))
    clean_logs=all(reports[m]["log_check"] is not None and reports[m]["log_check"]["timed_jit_warnings"]==0 for m in MODES)
    return dict(schema=1,plan_sha256=PLAN_SHA,mode_order=MODES,reports=reports,cross_mode_sequences=cross,
        graph_sequence_parity=parity,profile_ratios=ratios,timed_jit_log_check=clean_logs,
        limitations=["sequential independent engine loads; clock/thermal drift not controlled",
          "five repetitions per profile; no tail-latency claims",
          "synthetic token contexts; no task accuracy inference",
          "forced output lengths but BI-off may generate different tokens and route differently",
          "whole offline engine, not isolated GPU kernels or network serving"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:r=main(a.directory)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID OR INCOMPLETE: "+str(e)+"\n")
    raw=(json.dumps(r,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode(),end="")
    sys.exit(0 if r["graph_sequence_parity"] and r["timed_jit_log_check"] else 2)
