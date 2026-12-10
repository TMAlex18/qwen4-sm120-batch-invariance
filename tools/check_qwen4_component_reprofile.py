"""Independent profile reconstruction, raw event validation and exact-step pairing."""
import argparse,hashlib,inspect,json,math,statistics,sys
from pathlib import Path
from collections import Counter,defaultdict
import build_qwen4_reprofile_plan as plan
import check_qwen4_warmed_performance as base
from build_qwen4_performance_plan import build as build_benchmark
ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/"experiments/qwen4_component_reprofile_v2.py"
PLAN=ROOT/"benchmarks/performance-sm120/qwen4_reprofile_plan_v2.json"
PLAN_SHA="7e20267e3ec5de155f0eb97df6c7fd5b5cbf9f6a4cddb672c4d6a03a8abc0555"
MODES=plan.MODES
CATEGORIES={"model","graph_replay","moe","moe_shared","gdn","gdn_core","gdn_out_projection","norm","qsa","qsa_attention_impl","indexer","qsa_prepare","topk","prefill_score","indexer_select_prefill","indexer_select_decode","ple","hc_mix","hc_combine_and_mix","hc_combine","hc_down_path","hc_up_gate_mix","hc_combine_norm","hc_grouped_norm","hc_gate_mix","hc_silu","hc_down_gemm","hc_up_gemm"}
TOL=.005
def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def finite(x):return type(x) in (int,float) and math.isfinite(x)
def frozen_plan():
    p=plan.build();req(sha(PLAN)==PLAN_SHA and PLAN.read_bytes()==plan.encode(p),"plan")
    req(p["old_profile_validation_sha256"]=="daade148e46032260645532ab10da88a1cab56e2de435546b77e0e6ea2bd1bff","prior profile")
    return p
def audit_sample(sample,p,bench,mode,audited):
    # Same original sample contract and complete scheduler accounting;
    # only widen the two token-budget bounds for accepted strict modes.
    raw={k:v for k,v in sample.items() if k not in ("steps","replays")}
    base.sample_check(raw,p,bench,False,mode)
    if not audited:
        req("steps" not in sample and "replays" not in sample,"unexpected sample audit")
        return
    req(sha(ROOT/"tools/check_qwen4_warmed_performance.py")=="49cf56333dd48cfb01edeea45245c3a575ef2a6f0b8bb404489c5fae56c5e0a6","pinned sample validator")
    fn=base.audit
    if mode!="off_eager":
        s=inspect.getsource(fn)
        for a,b in (("0<n<=256","0<n<=258"),("total<=256","total<=258")):
            req(s.count(a)==1,"audit anchor");s=s.replace(a,b)
        ns=dict(fn.__globals__);exec(compile(s,"<profile258-audit>","exec"),ns);fn=ns["audit"]
    fn(sample,[len(bench["prompts"][k]) for k in p["prompts"]],p["output_tokens"],mode)
def validate_events(r,want,mode):
    req(all(r[k]==v for k,v in want.items()),"selected step identity")
    cs=Counter(x["category"] for x in r["calls"])
    req(dict(cs)==r["counts"] and set(cs)<=CATEGORIES,"call counts")
    rootcat="model" if want["execution"]=="eager" else "graph_replay"
    req(r["calls"][-1]["category"]==rootcat and r["calls"][-1]["id"]==0,"root event")
    if rootcat=="graph_replay":req(cs==Counter(graph_replay=1),"no Python component claim in captured replay")
    else:
        expected={"model":1,"moe":40,"gdn":30,"qsa":10,"indexer":10,"ple":1,"hc_down_path":81,"hc_up_gate_mix":81}
        if mode!="off_eager":expected.update(norm=30,hc_down_gemm=81,hc_up_gemm=81)
        req(all(cs[k]==v for k,v in expected.items()),"model route")
        req(cs["graph_replay"]==0 and cs["topk"]>=10,"selector route")
        if mode=="off_eager":req(cs["hc_down_gemm"]==0,"unexpected strict helper")
    calls={x["id"]:x for x in r["calls"]}
    req(len(calls)==len(r["calls"]) and set(calls)==set(range(len(calls))),"call identity")
    root=calls[0];req(root["parent"] is None and root["stream_role"]=="main","root")
    req(finite(root["ms"]) and root["ms"]>0 and abs(root["start_ms"])<=TOL and abs(root["end_ms"]-root["ms"])<=TOL,"root envelope")
    grouped=defaultdict(list);aux=defaultdict(list);outer=[];topk=[];down=[]
    for i,x in calls.items():
        req(type(i) is int and finite(x["ms"]) and x["ms"]>=0 and x["stream_role"] in ("main","aux"),"event schema")
        if i: req(type(x["parent"]) is int and 0<=x["parent"]<i,"call parent")
        if x["stream_role"]=="main":
            a,z=x["start_ms"],x["end_ms"]
            req(finite(a) and finite(z) and a>=-TOL and z>=a-TOL and z<=root["end_ms"]+TOL and abs(z-a-x["ms"])<=TOL,"main offset")
            if i:
                par=calls[x["parent"]]
                if par["stream_role"]=="main":
                    req(a>=par["start_ms"]-TOL and z<=par["end_ms"]+TOL,"nested same-stream range")
            grouped[x["category"]].append(x["ms"])
            if x["parent"]==0:outer.append((a,z,x["category"]))
        else:
            req("start_ms" not in x and "end_ms" not in x,"aux has no main offsets")
            aux[x["category"]].append(x["ms"])
        if x["category"]=="topk":
            req(type(x["rows"]) is int and 0<x["rows"]<=(256 if mode=="off_eager" else 258) and type(x["width"]) is int and 0<x["width"]<=4896,"topk geometry")
            req(type(x["prefill"]) is bool and x["canonical"] is (mode!="off_eager") and x["threshold"] is (mode!="off_eager"),"actual selector branch")
            topk.append({k:x[k] for k in ("rows","width","prefill","canonical","threshold","ms")})
        if x["category"]=="hc_down_gemm":
            req(x["rows"]==sum(q[-1] for q in want["rows"]) and x["projection"] in (256,272),"HC GEMM geometry")
            down.append(x["projection"])
    if mode!="off_eager" and rootcat=="model":
        req(Counter(down)==Counter({272:80,256:1}),"actual HC shapes")
        req(sum(x["rows"] for x in topk)==10*sum(q[-1] for q in want["rows"]),"actual strict Top-K rows")
    def stats(xs):
        return {k:dict(count=len(a),sum_ms=sum(a),median_ms=statistics.median(a)) for k,a in sorted(xs.items())}
    # Main-stream direct children only, with a disjoint union and explicit residual.
    # Offset rounding can produce a sub-microsecond overlap; clip to last end.
    cursor=0.;coverage=defaultdict(float)
    for a,z,cat in sorted(outer):
        req(a>=cursor-TOL,"overlap between direct main-stream envelopes")
        begin=max(cursor,0.,a);end=min(root["ms"],max(begin,z));coverage[cat]+=max(0.,end-begin)
        cursor=max(cursor,z)
    covered=sum(coverage.values());req(covered<=root["ms"]+TOL,"outer coverage")
    return dict(intervals=stats(grouped),aux_intervals=stats(aux),outer_main_ms=dict(sorted(coverage.items())),
                outer_uncovered_ms=max(0.,root["ms"]-covered),topk_shapes=topk,root_ms=root["ms"])
def validate_arm(directory,mode):
    selection=frozen_plan();d=load(directory/(mode+".json"))
    refpath,refsha=plan.REFS[mode];req(sha(refpath)==refsha,"reference bytes");ref=load(refpath)
    req(d["status"]=="completed" and d["profile_schema"]==2 and d["mode"]==mode and "error" not in d,"completed arm")
    req(d["profile_worker_sha256"]==sha(WORKER) and d["profile_plan_sha256"]==PLAN_SHA,"source/plan")
    req(d["probe_sha256"]==ref["probe_sha256"] and d["plan_sha256"]==selection["benchmark_plan_sha256"],"benchmark identity")
    req(d["installed_source_unchanged"] is True and d["imports_verified"] is True and d["global_bi"] is (mode!="off_eager"),"runtime")
    for k in ("params","actual_config","checkpoint_revision","device","torch","cuda","reference_overlay","dependencies","captures"):
        req(d[k]==ref[k],"reference drift "+k)
    if mode!="off_eager":req(d["resolved_scheduler"]==ref["resolved_scheduler"],"resolved scheduler")
    req(d["metric_sources"]==dict(ref["metric_sources"],**{
        "vllm/models/qwen4_exp/nvidia/model.py":"e8519db0ead8818c05136b90f19a5e16ffae884a4752250c3cc2880629ed1541",
        "vllm/models/qwen4_exp/nvidia/hyperconnection.py":"32927826670ec210d6fd2c8ed055067cf47b705436ec13109ed238313a217ac9",
        "vllm/model_executor/layers/layernorm.py":"4665111402aa69bb0cf1152ab6b4c2225d985c62a3f72316c0fc4d67e2ad7154"}),"additional source pins")
    bench=build_benchmark();profiles={p["name"]:p for p in bench["profiles"]};specs=selection["profiles"];n=len(specs)
    req(len(d["warmups"])==2*n and len(d["profile_results"])==2*n and not d["samples"] and d["completed_timed"]==0,"diagnostic coverage")
    def sample(s,spec,audited):
        audit_sample(s,profiles[spec["name"]],bench,mode,audited)
        if audited:req(s["steps"]==spec["expected_steps"][mode] and s["replays"]==spec["expected_replays"][mode],"exact schedule/replays")
        exact=[x["ids"] for x in s["requests"]]==spec["expected_ids"][mode]
        req(exact or mode=="off_eager","BI output drift")
        return exact
    for i,x in enumerate(d["warmups"]):
        rep,k=divmod(i,n);req(x["repeat"]==rep,"warmup order");sample(x,specs[k],rep==0)
    rows=[];counts=Counter();exact_samples=0
    for i,p in enumerate(d["profile_results"]):
        rep,k=divmod(i,n);spec=specs[k if rep==0 else n-1-k]
        req(p["repeat"]==rep and p["profile"]==spec["name"],"diagnostic order")
        exact=sample(p["sample"],spec,True);req(p["exact_archived_sequence"] is exact,"sequence verdict");exact_samples+=exact
        want=spec["selected"][mode];req(len(p["steps"])==len(want),"step count")
        for a,r in zip(want,p["steps"]):
            summary=validate_events(r,a,mode);counts.update(r["counts"])
            rows.append(dict(profile=spec["name"],repeat=rep,**a,**summary))
    req(len(rows)==2*sum(len(s["selected"][mode]) for s in specs),"selected rows")
    req(len(d["telemetry"])==2+2*len(d["profile_results"]),"telemetry coverage")
    for p in d["telemetry"]:req("RTX PRO 6000" in p["gpu"]["name"],"telemetry GPU")
    return dict(mode=mode,observations=len(rows),selected_steps=len(rows)//2,exact_archived_samples=exact_samples,profile_samples=2*n,call_counts=dict(counts),steps=rows)
def medians(report):
    groups=defaultdict(list)
    for x in report["steps"]:groups[x["key"]].append(x)
    out={}
    for key,rs in groups.items():
        req(len(rs)==2 and sorted(r["repeat"] for r in rs)==[0,1],"repeat pair")
        a,b=rs
        req(all(a[k]==b[k] for k in ("profile","rows","phase","execution","matched_off","step")),"repeat metadata")
        req(set(a["intervals"])==set(b["intervals"]),"repeat component coverage")
        med={k:statistics.median(x["intervals"][k]["sum_ms"] for x in rs) for k in a["intervals"]}
        out[key]=dict(profile=a["profile"],rows=a["rows"],phase=a["phase"],execution=a["execution"],step=a["step"],ms=med)
    return out
def pair(a,b,relation,root_only=False):
    rows=[]
    for k in sorted(set(a)&set(b)):
        x,y=a[k],b[k];req(x["rows"]==y["rows"] and x["phase"]==y["phase"] and x["profile"]==y["profile"],"pair identity")
        if root_only:
            if x["execution"]!="eager" or y["execution"]!="graph":continue
            old,new={"model_to_graph_replay":x["ms"]["model"]},{"model_to_graph_replay":y["ms"]["graph_replay"]}
        else:
            if x["execution"]!=y["execution"] or x["execution"]!="eager":continue
            old,new=x["ms"],y["ms"]
        keys=set(old)&set(new)
        rows.append(dict(key=k,profile=x["profile"],phase=x["phase"],rows=x["rows"],baseline_step=x["step"],candidate_step=y["step"],
                         intervals={z:dict(baseline_ms=old[z],candidate_ms=new[z],delta_ms=new[z]-old[z],ratio=new[z]/old[z] if old[z]>0 else None) for z in sorted(keys)}))
    phases={}
    for ph in ("prefill","mixed","decode"):
        rs=[x for x in rows if x["phase"]==ph];g=defaultdict(list)
        for r in rs:
            for k,v in r["intervals"].items():g[k].append(v)
        phases[ph]=dict(pairs=len(rs),components={k:dict(n=len(v),median_delta_ms=statistics.median(x["delta_ms"] for x in v),
             median_ratio=statistics.median(x["ratio"] for x in v if x["ratio"] is not None) if any(x["ratio"] is not None for x in v) else None) for k,v in sorted(g.items())})
    return dict(relation=relation,pair_count=len(rows),phases=phases,rows=rows)
def old_medians(mode):
    old=load(plan.PREV);req(sha(plan.PREV)=="daade148e46032260645532ab10da88a1cab56e2de435546b77e0e6ea2bd1bff","old summary")
    out={}
    for r in old["reports"][mode]["steps"]:
        key=r["profile"]+"/"+hashlib.sha256(plan.encode(r["rows"])).hexdigest()[:16]
        out[key]=dict(profile=r["profile"],rows=r["rows"],phase=r["phase"],execution="eager",step=r["step"],
                      ms={k:v["sum_ms"] for k,v in r["intervals"].items()})
    return out
def validate(directory):
    j=load(directory/"journal.json");p=frozen_plan()
    req(j["schema"]==2 and j["status"]=="completed" and j["modes"]==list(MODES) and j["plan_sha256"]==PLAN_SHA,"journal")
    req(j["identity"]==load(plan.ARCH/"g4-r2-20261210/supervisor.json")["identity"],"device identity")
    req([r["mode"] for r in j["runs"]]==list(MODES),"actual arm order")
    reports={}
    for m,r in zip(MODES,j["runs"]):
        req(r["status"]=="completed" and r["returncode"]==0 and r["profile_count"]==16 and r["report_status"]=="completed","arm journal")
        req(sha(directory/(m+".json"))==r["report_sha256"] and sha(directory/(m+".log"))==r["log_sha256"],"raw report/log")
        reports[m]=validate_arm(directory,m)
    a={m:medians(r) for m,r in reports.items()}
    pairs={
        "strict_eager_vs_off":pair(a["off_eager"],a["bi_eager"],"fresh exact rows; both Eager"),
        "strict_graph_eager_vs_strict_eager":pair(a["bi_eager"],a["bi_graph"],"same strict path, Eager steps only"),
        "graph_replay_vs_eager_forward":pair(a["bi_eager"],a["bi_graph"],"different root boundaries: replay vs Eager forward",True),
        "strict_eager_vs_old_v4":pair(old_medians("bi_eager"),a["bi_eager"],"historical V4; exact overlapping rows; one old observation vs two current"),
        "fresh_off_vs_old_off":pair(old_medians("off_eager"),a["off_eager"],"historical off; exact overlapping rows; diagnostic drift"),
    }
    req(pairs["strict_eager_vs_off"]["pair_count"]==31 and pairs["strict_graph_eager_vs_strict_eager"]["pair_count"]==31 and pairs["graph_replay_vs_eager_forward"]["pair_count"]==18,"pair coverage")
    return dict(schema=2,identity=j["identity"],plan_sha256=PLAN_SHA,reports=reports,comparisons=pairs,gate_pass=True,
        limitations=["inclusive CUDA event envelopes with instrumentation and launch gaps, not kernel timings",
                     "aux stream intervals are separate, nested ranges overlap; only direct main-stream children form outer envelope",
                     "Graph root replay vs Eager model-forward boundaries differ; no captured layer timings",
                     "two diagnostic repetitions per step; sequential mode arms, no clock lock",
                     "fresh off is Eager 256, strict is 258 with different numerical paths; not causal BI attribution",
                     "old V4/off profile comparisons use historical exact rows only, different instrumentation depth"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
