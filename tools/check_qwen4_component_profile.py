"""Validate diagnostic profile envelopes without treating them as kernel timings."""
import argparse,hashlib,json,math,statistics,sys
from collections import Counter,defaultdict
from pathlib import Path
from build_qwen4_component_profile_plan import build,encode,MODES,PROFILES
from check_qwen4_warmed_performance import sample_check
from build_qwen4_performance_plan import build as build_benchmark
ROOT=Path(__file__).resolve().parents[1]
PLAN_SHA="8cf40c4ce9288fb3d777d8cc4c9a740c9217b6e6a575c965f519180fac32b523"
CATEGORIES={"model","moe","gdn","gdn_core","gdn_out_projection","norm","qsa","qsa_attention_impl","indexer","topk","indexer_select_prefill","indexer_select_decode","ple","hc_mix","hc_combine_and_mix","hc_combine"}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def validate(path,mode):
    plan=build();require(hashlib.sha256(encode(plan)).hexdigest()==PLAN_SHA,"profile plan")
    bench=build_benchmark();profiles={p["name"]:p for p in bench["profiles"]}
    d=read(path)
    require(d["status"]=="completed" and d["profile_schema"]==1 and d["mode"]==mode and "error" not in d,"incomplete profile")
    require(d["profile_plan_sha256"]==PLAN_SHA and d["profile_worker_sha256"]==sha(ROOT/"experiments/qwen4_component_profile_v1.py"),"source identity")
    require(d["probe_sha256"]=="0794876fe12ee0e59d4487c6997f16cbfd5b1ccb132a2e907c1bb57e381174fd" and d["plan_sha256"]==plan["benchmark_plan_sha256"],"benchmark parent")
    require(d["checkpoint_revision"]=="849378c8db0d4537b7c6731738147378729d8920" and d["installed_source_unchanged"] and d["imports_verified"],"model/source check")
    require(d["global_bi"] is (mode=="bi_eager") and d["actual_config"]["graph"]=="NONE" and not d["captures"],"mode")
    ref=read(ROOT/"benchmarks/performance-sm120/g4-r2-20261210"/(mode+".json"))
    require(d["params"]==ref["params"] and d["actual_config"]==ref["actual_config"] and d["reference_overlay"]==ref["reference_overlay"] and d["dependencies"]==ref["dependencies"],"archived configuration/overlay drift")
    require(len(d["warmups"])==12 and len(d["profile_results"])==6 and d["completed_timed"]==0 and not d["samples"],"diagnostic coverage")
    def ids(s):return [x["ids"] for x in s["requests"]]
    for j,w in enumerate(d["warmups"]):
        rep,k=divmod(j,6);spec=plan["profiles"][k];p=profiles[spec["name"]]
        require(w["repeat"]==rep,"warmup order")
        sample_check(w,p,bench,rep==0,mode)
        if rep==0:require(w["steps"]==spec["expected_steps"][mode],"warmup step identity")
        if mode=="bi_eager":require(ids(w)==spec["expected_ids"][mode],"BI warmup numerical drift")
    rows=[];counts=Counter();paired={}
    for spec,p in zip(plan["profiles"],d["profile_results"]):
        name=spec["name"];require(p["profile"]==name,"profile order")
        sample=p["sample"];sample_check(sample,profiles[name],bench,True,mode)
        require(sample["steps"]==spec["expected_steps"][mode],"scheduled shape drift")
        exact=ids(sample)==spec["expected_ids"][mode]
        require(p["exact_archived_sequence"]==exact and (exact or mode=="off_eager"),"output gate")
        require(len(p["steps"])==len(spec["selected"][mode]),"selected step count")
        for expected,r in zip(spec["selected"][mode],p["steps"]):
            require(all(r[k]==v for k,v in expected.items()),"selected step identity")
            cs=Counter(x["category"] for x in r["calls"])
            require(dict(cs)==r["counts"] and set(cs)<=CATEGORIES,"call counts")
            require(all(cs[k]==v for k,v in {"model":1,"moe":40,"gdn":30,"qsa":10,"indexer":10,"ple":1}.items()),"model route coverage")
            if mode=="bi_eager":require(cs["norm"]==30,"fixed norm coverage")
            require(r["calls"][-1]["category"]=="model","model envelope")
            groups=defaultdict(list)
            for x in r["calls"]:
                require(type(x["ms"]) in (int,float) and math.isfinite(x["ms"]) and x["ms"]>=0,"event duration")
                if x["category"]=="topk":
                    require(type(x["rows"]) is int and 0<x["rows"]<=256 and type(x["width"]) is int and 0<x["width"]<=4896,"topk geometry")
                    require(type(x["prefill"]) is bool and x["canonical"] is (mode=="bi_eager"),"topk branch")
                groups[x["category"]].append(x["ms"])
            stats={k:dict(count=len(a),sum_ms=sum(a),median_ms=statistics.median(a)) for k,a in sorted(groups.items())}
            require(stats["model"]["sum_ms"]>0,"empty model duration")
            row=dict(profile=name,**expected,intervals=stats,
                topk_shapes=[{k:x[k] for k in ("rows","width","prefill","canonical","ms")} for x in r["calls"] if x["category"]=="topk"])
            rows.append(row);counts.update(cs)
            if expected["pair"]:paired[expected["pair"]]=row
    require(len(rows)==30 and len(paired)==23,"diagnostic coverage")
    return dict(mode=mode,selected_steps=len(rows),matched_steps=len(paired),call_counts=dict(counts),steps=rows),paired
def compare(a,b):
    require(set(a)==set(b),"pair keys")
    pairs=[]
    for key in a:
        x,y=a[key],b[key]
        require(x["rows"]==y["rows"] and x["phase"]==y["phase"],"unmatched pair")
        shared=set(x["intervals"])&set(y["intervals"])
        ratios={k:y["intervals"][k]["sum_ms"]/x["intervals"][k]["sum_ms"] for k in sorted(shared) if x["intervals"][k]["sum_ms"]>0}
        pairs.append(dict(pair=key,phase=x["phase"],off_step=x["step"],bi_step=y["step"],rows=x["rows"],bi_over_off=ratios))
    return pairs
def main(directory):
    out={};p={}
    journal=read(directory/"journal.json")
    require(journal["schema"]==1 and journal["status"]=="completed" and journal["modes"]==list(MODES),"journal")
    require([r["mode"] for r in journal["runs"]]==list(MODES),"journal mode order")
    reference=read(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")
    require(journal["identity"]==reference["identity"],"different physical GPU/boot from performance baseline")
    for m,row in zip(MODES,journal["runs"]):
        require(row["status"]=="completed" and row["returncode"]==0 and row["profile_count"]==6 and row["report_status"]=="completed","arm journal")
        require(sha(directory/(m+".json"))==row["report_sha256"],"raw report digest")
        log=directory/(m+".log")
        require(log.is_file() and sha(log)==row["log_sha256"],"raw log digest")
        out[m],p[m]=validate(directory/(m+".json"),m)
    return dict(schema=1,profile_plan_sha256=PLAN_SHA,identity=journal["identity"],reports=out,matched=compare(p["off_eager"],p["bi_eager"]),
        limitations=["inclusive current-stream event envelopes with launch/instrumentation gaps, not kernel duration",
                     "nested ranges overlap; do not sum them to derive total",
                     "single diagnostic observation per matched step, not statistical performance",
                     "unmatched mixed steps are characterized separately; no paired attribution",
                     "BI/off model backend and numerical paths differ"])
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("directory",type=Path);parser.add_argument("--output",type=Path);a=parser.parse_args()
    try:r=main(a.directory)
    except (ValueError,KeyError,TypeError,OSError) as e:parser.exit(1,"INVALID: "+str(e)+"\n")
    raw=(json.dumps(r,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
