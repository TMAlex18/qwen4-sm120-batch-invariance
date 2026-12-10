"""Compare pristine BI-off and passing V3 on the identical frozen/mixed workload."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from check_regression import exact_output,exact_step,require,summarize,validate_output
from check_qwen4_full_bi_regression import plan_for,METRIC_KEYS

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="52ce1262fe39bfeb065da16d3e455186aebf41b86fd95e3919b499de32724b64"
V3_REPORT_SHA="b52e849fa009bebbba1ad891342d736895b79dbee5d99d15a49f13ebe72bb0bc"
V3_RECORDS_SHA="ea7aeb39735c3ec53de04f706bc4efbe82bd08ab2e783a0460df6712380e7953"
CASES_SHA="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def read_rows(p):
    with p.open(encoding="utf-8") as f:
        rows=[]
        for line in f:
            require(line.endswith("\n"),"partial JSONL record")
            rows.append(json.loads(line))
    return rows

def identity(r):
    return (r["suite"],r["condition"],r["names"],r["limit"],r["trial"])

def validate_control_steps(steps,expected,tr):
    state={};phase=Counter();scheduled=multi=0
    require(bool(steps),"empty schedule")
    for step in steps:
        require(0<len(step)<=4,"invalid step width")
        seen=set();total=0;pre=dec=False
        for row in step:
            require(len(row)==4 and all(type(v) is int for v in row),"invalid scheduler row")
            rid,prior,prompt,n=row
            require(rid>=0 and rid not in seen and 0<prompt<=1024 and 0<=prior<1024 and 0<n<=256,"invalid scheduler coordinates")
            seen.add(rid);total+=n;scheduled+=1;multi+=n>1
            if rid not in state:require(rid==len(state) and prior==0,"initial scheduler state")
            else:require(state[rid]==(prompt,prior),"state discontinuity")
            if prior<prompt:
                pre=True;require(prior+n<=prompt,"prefill exceeds prompt")
            else:
                dec=True;require(n==1,"non-spec decode width")
            require(prior+n<=1024,"context bound")
            state[rid]=(prompt,prior+n)
        require(total<=256,"step token budget")
        phase["mixed" if pre and dec else "prefill" if pre else "decode"]+=1
    require(Counter(state.values())==Counter((p,p+n-1) for p,n in expected),"request/token accounting")
    require(tr.get("schedule_calls")==len(steps) and tr.get("scheduled_steps")==scheduled
            and tr.get("multi_token_steps",0)==multi,"scheduler trace accounting")
    require(sum(tr.get("gdn_"+k,0) for k in ("prefill","decode","mixed"))==tr.get("gdn_calls"),"GDN phase coverage")
    return phase

def compare(a,b):
    # Compare logprobs only through the first generated-token divergence.
    # Later positions may condition on different prefixes.
    prefix=0
    for x,y in zip(a["ids"],b["ids"]):
        if x!=y:break
        prefix+=1
    top_pairs=[]
    for x,y in zip(a["top"][:prefix+1],b["top"][:prefix+1]):
        common=set(x)&set(y)
        top_pairs.append((exact_step(x,y),len(common),
            statistics.mean(abs(x[k]-y[k]) for k in common) if common else None))
    return dict(token_exact=a["ids"]==b["ids"],output_exact=exact_output(a,b) and a["finish"]==b["finish"],
                first_token_exact=a["ids"][0]==b["ids"][0],common_prefix=prefix,top_pairs=top_pairs)

def aggregate(rows):
    pairs=[t for r in rows for t in r["top_pairs"]]
    mae=[x[2] for x in pairs if x[2] is not None]
    return dict(n=len(rows),token_exact=sum(r["token_exact"] for r in rows),
        output_exact=sum(r["output_exact"] for r in rows),
        first_token_exact=sum(r["first_token_exact"] for r in rows),
        mean_common_prefix=statistics.mean(r["common_prefix"] for r in rows),
        same_history_logprob_steps=len(pairs),exact_top20_steps=sum(x[0] for x in pairs),
        mean_top20_overlap=statistics.mean(x[1] for x in pairs),
        mean_common_logprob_mae=statistics.mean(mae) if mae else None)

def validate(report_path,records_path):
    d=json.loads(report_path.read_bytes())
    require(d.get("status")=="completed" and "error" not in d,"control incomplete")
    require(d["mode"]=="BI_OFF_PRISTINE" and d["global_bi"] is False and d["pristine_imports"] is True,"control provenance")
    require(d["installed_source_unchanged"] is True and d["probe_sha256"]==PROBE_SHA,"source integrity")
    p=ROOT/"benchmarks/full-model-bi"
    vr=p/"qwen4_full_bi_regression_v2.json";vf=p/"qwen4_full_bi_regression_v2_records.jsonl"
    require(sha(vr)==V3_REPORT_SHA and sha(vf)==V3_RECORDS_SHA,"V3 evidence hash")
    v=json.loads(vr.read_bytes())
    require(d["reference_overlay"]==v["overlay"] and d["dependencies"]==v["dependencies"],"reference manifest")
    require(all(d[k]==v[k] for k in ("device","torch","cuda","checkpoint_revision","cases_sha256","actual_config","prompt_sha256","prompt_lengths","plan_counts")),"control configuration mismatch")
    params=dict(v["params"]);params["additional_config"]=dict(params["additional_config"]);params["additional_config"].pop("qwen4_sm120_bi")
    require(d["params"]==params,"unexpected serving parameter change")
    require(d["records_bytes"]==records_path.stat().st_size and d["records_sha256"]==sha(records_path),"records hash/size")
    require(d["completed_calls"]==532 and d["completed_by_suite"]==d["plan_counts"]=={"frozen":514,"mixed":18},"plan count")
    cases=ROOT/"benchmarks/baseline/cases.json"
    require(sha(cases)==CASES_SHA,"cases hash")
    prompts,plan=plan_for(json.loads(cases.read_bytes()))
    rows=read_rows(records_path);on=read_rows(vf)
    require(len(rows)==len(on)==len(plan)==532,"record count")
    results=defaultdict(list);timings=defaultdict(list);frozen={};refs={};mixed=[];accounting=[];phases=Counter()
    for r,b,expected in zip(rows,on,plan):
        require(identity(r)==identity(b)==expected,"call identity")
        suite,label,names,n,trial=expected
        require(len(r["outputs"])==len(b["outputs"])==len(names),"output cardinality")
        require(type(r["elapsed"]) in (int,float) and math.isfinite(r["elapsed"]) and r["elapsed"]>0,"control timing")
        tr=r["trace"];m=r["metrics"];steps=r["steps"]
        require(all(type(v) is int and v>=0 for v in tr.values()),"invalid trace")
        require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in m.values()),"invalid metric")
        ns=tr.get("schedule_calls",0)
        route=(ns>0 and tr.get("scheduler_original")==ns
               and tr.get("gdn_original")==tr.get("gdn_calls")==30*ns
               and tr.get("indexer_calls")==10*ns and tr.get("qsa_owner_calls")==10*ns and tr.get("ple_calls")==ns)
        nocache=all(m.get(k,0)==0 for k in METRIC_KEYS)
        single=n==1 and suite=="frozen"
        one=(not single or (m.get("iterations")==1 and ns==1 and m.get("iteration_tokens")==sum(len(prompts[k]) for k in names)+len(names) and len(steps)==1))
        require(r["route_ok"] is route and r["no_cache_or_spec"] is nocache and r["one_iteration_verified"] is one,"accounting verdict")
        if not route or not one or not nocache:accounting.append([suite,label,trial])
        for o in r["outputs"]:
            validate_output(o,n)
            if suite=="mixed":require(len(o["ids"])==16,"forced output count")
        phases.update(validate_control_steps(steps,[(len(prompts[k]),len(o["ids"])) for k,o in zip(names,r["outputs"])],tr))
        group="mixed" if suite=="mixed" else "frozen_first_token" if n==1 else "frozen_generation"
        for a,z in zip(r["outputs"],b["outputs"]):
            c=compare(a,z);results[group].append(c)
            if len(names)==1:results["singleton_"+group].append(c)
        # Only compare call durations on matched actual generation lengths
        # and matched scheduler step counts, still not a controlled perf run.
        if ([len(o["ids"]) for o in r["outputs"]]==[len(o["ids"]) for o in b["outputs"]]
                and len(steps)==len(b["steps"])):
            timings[group].append(b["elapsed"]/r["elapsed"])
        if suite=="frozen":frozen[label,trial]=r
        elif label.startswith("mixed_ref/"):refs[names[0]]=r["outputs"][0]
        else:mixed.append(r)
    require(accounting==d["accounting_failures"],"accounting failure list")
    require(len(frozen)==514 and len(refs)==6 and len(mixed)==12,"control coverage")
    mixed_cmp=[compare(refs[k],o) for r in mixed for k,o in zip(r["names"],r["outputs"])]
    result=dict(control_frozen=summarize(frozen),control_mixed=aggregate(mixed_cmp),
        cross_mode={k:aggregate(v) for k,v in sorted(results.items())},
        control_scheduler_phases=dict(phases),accounting_failures=accounting,
        exploratory_matched_call_latency_ratio_v3_over_off={k:dict(n=len(v),median=statistics.median(v),
        min=min(v),max=max(v)) for k,v in sorted(timings.items()) if v})
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);p.add_argument("records",type=Path);a=p.parse_args()
    try:r=validate(a.report,a.records)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID CONTROL: "+str(e)+"\n")
    print(json.dumps(r,indent=2,allow_nan=False))
    sys.exit(0 if not r["accounting_failures"] else 2)
