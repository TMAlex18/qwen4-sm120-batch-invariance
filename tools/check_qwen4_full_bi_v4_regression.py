"""Independent V4 regression validation, including V3 numerical compatibility."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

from check_regression import exact_output, require, summarize
from build_qwen4_v4_regression_plan import build, encode, CASES_SHA
import build_qwen4_bi_long_candidate as builder

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="17ccade2ac96d9f2c7272b956ce057079f63cb99d2fa073f7efef8e1045c4bfa"
PLAN_SHA="d36d2ad57598df5da159d83b8bf308f95a45e865dfa056aaf31d64cd5b892907"
V3_REPORT_SHA="b52e849fa009bebbba1ad891342d736895b79dbee5d99d15a49f13ebe72bb0bc"
V3_RECORDS_SHA="ea7aeb39735c3ec53de04f706bc4efbe82bd08ab2e783a0460df6712380e7953"
V4_SMOKE_SHA="156872f4aa87e7bafc7043c1f479345406077faae523bc8be772feb200f13f92"
METRIC_KEYS=("vllm:prefix_cache_queries","vllm:prefix_cache_hits",
             "vllm:spec_decode_num_draft_tokens","vllm:spec_decode_num_accepted_tokens")

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def rows(p):
    out=[]
    with Path(p).open(encoding="utf-8") as f:
        for line in f:
            require(line.endswith("\n"),"partial record")
            out.append(json.loads(line))
    return out

def validate_steps(steps,expected,tr):
    require(isinstance(steps,list) and bool(steps),"missing scheduler steps")
    state={};phases=Counter();scheduled=multi=tokens=competitive=max_visible=0
    for step in steps:
        require(isinstance(step,list) and 1<=len(step)<=4,"step width")
        seen=set();total=0;pre=dec=False
        for row in step:
            require(isinstance(row,list) and len(row)==4 and all(type(x) is int for x in row),"scheduler row")
            rid,prior,prompt,n=row
            require(rid>=0 and rid not in seen and 0<prompt<=16384 and 0<=prior<16384 and 0<n<=256,"scheduler range")
            seen.add(rid);total+=n;scheduled+=1;multi+=n>1
            if rid not in state:require(rid==len(state) and prior==0,"initial request state")
            else:require(state[rid]==(prompt,prior),"state discontinuity")
            if prior<prompt:
                pre=True
                require(prior%64==0 and prior+n<=prompt and (not prior or n!=1),"prefill boundary")
                if prior+n<prompt:require(n%64==0 and prompt-prior-n>=2,"non-final chunk alignment")
            else:
                dec=True;require(n==1,"non-spec decode width")
            require(prior+n<=16384,"context bound")
            state[rid]=(prompt,prior+n)
            competitive+=sum((prior+t+1)//4>512 for t in range(n))
            max_visible=max(max_visible,(prior+n)//4)
        require(total<=256,"step token budget")
        tokens+=total;phases["mixed" if pre and dec else "prefill" if pre else "decode"]+=1
    require(Counter(state.values())==Counter((p,p+g-1) for p,g in expected),"final request state")
    require(tr.get("schedule_calls")==len(steps) and tr.get("scheduled_steps")==scheduled
            and tr.get("multi_token_steps",0)==multi,"scheduler counters")
    require(tr.get("gdn_calls")==30*len(steps),"GDN coverage")
    for k in ("prefill","decode","mixed"):
        require(tr.get("gdn_"+k,0)==30*phases[k],"GDN phase "+k)
    route=(not tr.get("scheduler_other",0)
        and tr.get("gdn_candidate")==tr.get("fixed_norm_calls")==30*len(steps)
        and tr.get("indexer_calls")==tr.get("indexer_candidate")==10*len(steps)
        and tr.get("ple_calls")==tr.get("ple_candidate")==len(steps)
        and tr.get("qsa_calls",0)>0 and tr.get("qsa_calls")==tr.get("qsa_fixed2")
        and tr.get("canonical_calls",0)>0 and tr.get("canonical_rows")==10*tokens
        and tr.get("competitive_rows",0)==10*competitive
        and tr.get("max_visible_groups",0)==max_visible)
    return route,dict(phases),competitive,max_visible,tokens

def validate_output(o,limit,forced):
    require(0<len(o["ids"])==len(o["top"])<=limit and isinstance(o["finish"],str) and isinstance(o["text"],str),"output length/schema")
    require(not forced or len(o["ids"])==limit,"forced output length")
    for t,d in zip(o["ids"],o["top"]):
        require(type(t) is int and t>=0 and isinstance(d,dict) and len(d)>=20 and str(t) in d,"Top-20 coverage")
        require(all(k.isascii() and k.isdigit() and str(int(k))==k and type(v) in (int,float) and math.isfinite(v) for k,v in d.items()),"logprob schema")

def same(a,b):
    return exact_output(a,b) and a["finish"]==b["finish"]

def compare(ref,o):
    return dict(comparisons=1,token_exact=int(ref["ids"]==o["ids"]),output_exact=int(same(ref,o)))

def identity(r):
    return tuple(r[k] for k in ("suite","condition","names","limit","trial"))

def validate(report_path,records_path):
    d=load(report_path)
    require(d.get("status")=="completed" and "error" not in d,"run incomplete")
    require(d["probe_sha256"]==PROBE_SHA and d["cases_sha256"]==CASES_SHA and d["plan_sha256"]==PLAN_SHA,"runner/plan identity")
    require(d["installed_source_unchanged"] is True and "RTX PRO 6000" in d["device"],"source/hardware")
    b=ROOT/"benchmarks/full-model-bi"
    v3r=b/"qwen4_full_bi_regression_v2.json";v3f=b/"qwen4_full_bi_regression_v2_records.jsonl"
    v4s=b/"qwen4_full_bi_long_smoke_v1.json"
    require(sha(v3r)==V3_REPORT_SHA and sha(v3f)==V3_RECORDS_SHA and sha(v4s)==V4_SMOKE_SHA,"prior evidence digest")
    old=load(v4s)
    require(all(d[k]==old[k] for k in ("overlay","dependencies","checkpoint_revision","params","actual_config","device","torch","cuda","cases_sha256")),"V4 smoke configuration mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        manifest=builder.build(Path(tmp)/"overlay")
    require(d["overlay"]==manifest["files"] and d["dependencies"]==manifest["dependencies"],"overlay identity")
    cases=ROOT/"benchmarks/baseline/cases.json";require(sha(cases)==CASES_SHA,"cases hash")
    plan=build(load(cases));require(hashlib.sha256(encode(plan)).hexdigest()==PLAN_SHA,"reconstructed workload digest")
    prompts=plan["prompts"];calls=plan["calls"]
    require(d["prompt_lengths"]=={k:len(v) for k,v in prompts.items()},"prompt lengths")
    require(d["prompt_sha256"]=={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()},"prompt identity")
    require(d["records_bytes"]==Path(records_path).stat().st_size and d["records_sha256"]==sha(records_path),"records digest")
    actual=rows(records_path);prior=rows(v3f)
    require(len(actual)==len(calls)==d["completed_calls"]==583 and len(prior)==532,"record count")
    require(d["completed_by_suite"]==d["plan_counts"]=={"long":51,"mixed":18,"frozen":514},"suite coverage")
    refs={};mixed_refs={};mixed_rows=[];frozen={};long_summary=Counter();cross=Counter();cross_by_suite={"frozen":Counter(),"mixed":Counter()}
    phases=Counter();long_phases=Counter();accounting=[];long_fail=[];cross_fail=[];mixed_fail=[];missing_mixed=[]
    competitive=max_visible=norm=canonical=0;max_context_requests=0
    prior_idx=0;route_count=single_count=0
    for r,c in zip(actual,calls):
        require(all(r[k]==v for k,v in c.items()),"call identity")
        suite,label,names,n,trial=identity(r)
        require(len(r["outputs"])==len(names),"output count")
        require(type(r["elapsed"]) in (int,float) and math.isfinite(r["elapsed"]) and r["elapsed"]>0,"elapsed")
        for o in r["outputs"]:validate_output(o,n,c["forced"])
        require(all(type(v) is int and v>=0 for v in r["trace"].values()),"trace schema")
        require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in r["metrics"].values()),"metrics")
        tr=r["trace"];m=r["metrics"]
        route,p,comp,mv,tokens=validate_steps(r["steps"],[(len(prompts[k]),len(o["ids"])) for k,o in zip(names,r["outputs"])],tr)
        phases.update(p);competitive+=comp;max_visible=max(max_visible,mv)
        canonical+=tr.get("canonical_rows",0);norm+=tr.get("fixed_norm_calls",0);route_count+=route
        nocache=all(m.get(k,0)==0 for k in METRIC_KEYS)
        single=suite=="frozen" and n==1
        one=(not single or (m.get("iterations")==1 and tr.get("schedule_calls")==1
            and m.get("iteration_tokens")==sum(len(prompts[k]) for k in names)+len(names) and len(r["steps"])==1))
        single_count+=single and one
        require(r["route_ok"] is route and r["no_cache_or_spec"] is nocache and r["one_iteration_verified"] is one,"accounting verdict")
        if not route or not nocache or not one:accounting.append([suite,label,trial])
        if suite=="long":
            long_phases.update(p)
            max_context_requests+=sum(len(prompts[k])+len(o["ids"])==16384 for k,o in zip(names,r["outputs"]))
            require(len(r["checks"])==len(names),"long comparisons")
            if c["reference"]:
                require(len(names)==1 and names[0] not in refs,"reference identity")
                refs[names[0]]=r["outputs"][0]
            for k,o,z in zip(names,r["outputs"],r["checks"]):
                cmp=compare(refs[k],o)
                require(z==dict(name=k,token_exact=bool(cmp["token_exact"]),output_exact=bool(cmp["output_exact"])),"long comparison verdict")
                if not c["reference"]:
                    long_summary.update(cmp)
                    if not cmp["output_exact"]:long_fail.append([label,trial,k])
            if any(len(prompts[k])<=64 for k in names) and any(len(prompts[k])>1024 for k in names) and not p.get("mixed",0):
                missing_mixed.append([suite,label,trial])
        else:
            require(r["checks"]==[] and not c["reference"],"short record")
            old_row=prior[prior_idx];prior_idx+=1
            require(identity(old_row)==identity(r) and len(old_row["outputs"])==len(names),"prior workload identity")
            for k,a,o in zip(names,old_row["outputs"],r["outputs"]):
                cmp=compare(a,o);cross.update(cmp);cross_by_suite[suite].update(cmp)
                if not cmp["output_exact"]:cross_fail.append([suite,label,trial,k])
            if suite=="frozen":frozen[label,trial]=r
            elif label.startswith("mixed_ref/"):
                require(len(names)==1 and names[0] not in mixed_refs,"mixed reference identity");mixed_refs[names[0]]=r["outputs"][0]
            else:
                mixed_rows.append(r)
                if not p.get("mixed",0):missing_mixed.append([suite,label,trial])
    require(len(refs)==15 and len(frozen)==514 and len(mixed_refs)==6 and len(mixed_rows)==12 and prior_idx==532,"reference/round coverage")
    require(dict(long_summary)==d["long_summary"] and long_summary["comparisons"]==88 and long_fail==d["long_failed"],"long summary")
    require(accounting==d["accounting_failures"],"accounting list")
    require(d["worker_long_gate"] is (not accounting and not long_fail),"worker gate")
    require(max_context_requests>=5 and max_visible==4095 and competitive>0,"missing maximum-context/competitive coverage")
    require(cross["comparisons"]==1059,"cross-version comparison coverage")
    fs=summarize(frozen)
    frozen_ok=(all(x["exact_top20"]==x["n"]==x["top1"] for x in fs["single_token"].values())
              and fs["long_generation_vs_serial"]["exact_output"]==fs["long_generation_vs_serial"]["n"]
              and fs["repeated_conditions"]["exact_output"]==fs["repeated_conditions"]["n"])
    mixed=Counter()
    for r in mixed_rows:
        for k,o in zip(r["names"],r["outputs"]):
            cmp=compare(mixed_refs[k],o);mixed.update(cmp)
            if not cmp["output_exact"]:mixed_fail.append([r["condition"],k])
    require(mixed["comparisons"]==32,"mixed comparisons")
    invariance=frozen_ok and not long_fail and not mixed_fail and not missing_mixed and not accounting
    return dict(verified_calls=len(actual),route_exact_calls=route_count,verified_single_iteration_calls=single_count,
        frozen=fs,frozen_gate=frozen_ok,mixed=dict(mixed),long=dict(long_summary),
        prior_v3_comparison=dict(cross),prior_v3_by_suite={k:dict(v) for k,v in cross_by_suite.items()},
        scheduler_phases=dict(phases),long_scheduler_phases=dict(long_phases),competitive_query_rows=competitive,
        canonical_query_rows=canonical,fixed_norm_calls=norm,max_visible_groups=max_visible,
        max_context_requests=max_context_requests,missing_mixed_coverage=missing_mixed,
        accounting_failures=accounting,long_failed=long_fail,mixed_failed=mixed_fail,prior_v3_failed=cross_fail,
        observed_batch_invariance=invariance,prior_v3_compatibility=not cross_fail,
        gate_pass=invariance and not cross_fail)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);p.add_argument("records",type=Path);a=p.parse_args()
    try:r=validate(a.report,a.records)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID REPORT: "+str(e)+"\n")
    print(json.dumps(r,indent=2,allow_nan=False))
    sys.exit(0 if r["gate_pass"] else 2)
