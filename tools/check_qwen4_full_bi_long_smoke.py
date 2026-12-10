"""Verify the V4 real-checkpoint long-context smoke independently."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

from check_regression import exact_output, require
import build_qwen4_bi_long_candidate as builder

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="6745680aada80bf2b5eb82765dfa8b00c3aa087ad0cd4fc8f54c889d3b4d9799"
CASES_SHA="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"
V3_SHA="b52e849fa009bebbba1ad891342d736895b79dbee5d99d15a49f13ebe72bb0bc"
INTEGRATION_SHA="4cfb6f9805563b8669fe24d57650d5b5a02931fbcc4c7aa3a60229f9e42e9605"
METRIC_KEYS=("vllm:prefix_cache_queries","vllm:prefix_cache_hits",
             "vllm:spec_decode_num_draft_tokens","vllm:spec_decode_num_accepted_tokens")
LENGTHS=(1089,2052,4097,16320)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())

def plan_for(cases):
    primary={r["name"]:r["ids"] for r in cases if r["family"]=="primary"}
    shorts=["arithmetic","science_en"]
    prompts={k:primary[k] for k in shorts}
    seed=primary["arithmetic"];filler=[t for t in seed if 0<=t<248000]
    for n in LENGTHS:
        extra=n-len(seed)
        prompts[f"long_{n}"]=(filler*((extra+len(filler)-1)//len(filler)))[:extra]+seed
    longs=[f"long_{n}" for n in LENGTHS]
    plan=[("serial/"+k,[k],True) for k in shorts+longs]
    plan.extend([("short_batch",shorts*2,False),("short_reverse",(shorts*2)[::-1],False)])
    for i,k in enumerate(longs):
        s=shorts[i%2]
        plan.extend([("pair/"+s+"/"+k,[s,k],False),("reverse/"+k+"/"+s,[k,s],False)])
    plan.extend([("quad/page_budget",[shorts[0],longs[0],shorts[1],longs[1]],False),
                 ("quad/competitive",[longs[2],shorts[0],longs[3],shorts[1]],False)])
    return prompts,plan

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
    require(Counter(state.values())==Counter((p,p+7) for p in expected),"final request state")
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
    return route,dict(phases),competitive,max_visible

def validate_output(o):
    require(len(o["ids"])==len(o["top"])==8 and isinstance(o["finish"],str),"output length")
    for t,d in zip(o["ids"],o["top"]):
        require(type(t) is int and t>=0 and len(d)>=20 and str(t) in d,"Top-20 coverage")
        require(all(k.isascii() and k.isdigit() and str(int(k))==k and type(v) in (int,float) and math.isfinite(v) for k,v in d.items()),"logprob schema")

def validate(report_path,records_path):
    d=load(report_path)
    require(d.get("status")=="completed" and "error" not in d,"incomplete smoke")
    require(d["probe_sha256"]==PROBE_SHA and d["cases_sha256"]==CASES_SHA,"probe/cases digest")
    require(d["installed_source_unchanged"] is True and "RTX PRO 6000" in d["device"],"source/hardware")
    old_path=ROOT/"benchmarks/full-model-bi/qwen4_full_bi_regression_v2.json"
    require(sha(old_path)==V3_SHA and sha(ROOT/"benchmarks/qsa-indexer-sm120/qsa_indexer_long_integration_v1.json")==INTEGRATION_SHA,"prior evidence")
    old=load(old_path)
    with tempfile.TemporaryDirectory() as tmp:
        manifest=builder.build(Path(tmp)/"overlay")
    require(d["overlay"]==manifest["files"] and d["dependencies"]==manifest["dependencies"],"V4 overlay identity")
    require(all(d[k]==old[k] for k in ("checkpoint_revision","device","torch","cuda","cases_sha256")),"runtime identity")
    params=dict(old["params"]);params["max_model_len"]=16384
    params["additional_config"]=dict(params["additional_config"],qwen4_sm120_bi_long_context=True)
    require(d["params"]==params,"explicit engine parameters")
    actual=dict(old["actual_config"],max_model_len=16384,long_context_optin=True)
    require(d["actual_config"]==actual,"actual engine configuration")
    cases=ROOT/"benchmarks/baseline/cases.json";require(sha(cases)==CASES_SHA,"local cases")
    prompts,plan=plan_for(load(cases))
    require(d["prompt_lengths"]=={k:len(v) for k,v in prompts.items()},"prompt lengths")
    require(d["prompt_sha256"]=={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()},"prompt identity")
    require(d["records_bytes"]==Path(records_path).stat().st_size and d["records_sha256"]==sha(records_path),"records digest")
    rows=[]
    with Path(records_path).open(encoding="utf-8") as f:
        for line in f:
            require(line.endswith("\n"),"partial record")
            rows.append(json.loads(line))
    require(len(rows)==len(plan)==d["plan_count"]==d["completed_calls"]==18,"plan coverage")
    refs={};summary=Counter();phases=Counter();accounting=[];fail=[];missing_mixed=[];competitive=max_visible=norm=canonical=0
    for r,(label,names,is_ref) in zip(rows,plan):
        require((r["label"],r["names"],r["reference"],r["limit"])==(label,names,is_ref,8),"call identity")
        require(len(r["outputs"])==len(names)==len(r["checks"]),"output coverage")
        require(all(type(v) is int and v>=0 for v in r["trace"].values()),"trace schema")
        require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in r["metrics"].values()),"metrics")
        tr=r["trace"];m=r["metrics"]
        route,p,c,mv=validate_steps(r["steps"],[len(prompts[k]) for k in names],tr)
        phases.update(p);competitive+=c;max_visible=max(max_visible,mv)
        norm+=tr.get("fixed_norm_calls",0);canonical+=tr.get("canonical_rows",0)
        nocache=all(m.get(k,0)==0 for k in METRIC_KEYS)
        # The worker's route gate does not use the extra max-visible check.
        require(r["route_ok"] is route and r["no_cache_or_spec"] is nocache,"route verdict")
        if not route or not nocache:accounting.append(label)
        if not is_ref and any(k.startswith("long_") for k in names) and not p.get("mixed",0):missing_mixed.append(label)
        for k,o,z in zip(names,r["outputs"],r["checks"]):
            validate_output(o)
            if is_ref:
                require(len(names)==1 and k not in refs,"reference identity");refs[k]=o
            ref=refs[k]
            result=dict(name=k,token_exact=o["ids"]==ref["ids"],output_exact=exact_output(o,ref) and o["finish"]==ref["finish"])
            require(z==result,"comparison verdict")
            if not is_ref:
                summary["comparisons"]+=1;summary["token_exact"]+=result["token_exact"];summary["output_exact"]+=result["output_exact"]
                if not result["output_exact"]:fail.append([label,k])
    require(dict(summary)==d["summary"] and summary["comparisons"]==32,"summary")
    require(accounting==d["accounting_failures"],"accounting summary")
    passed=not accounting and not fail
    require(d["pass_gate"] is passed,"worker numerical gate")
    require(max_visible>=4080 and competitive>0,"missing long competitive coverage")
    return dict(**summary,verified_calls=len(rows),scheduler_phases=dict(phases),competitive_query_rows=competitive,
                canonical_query_rows=canonical,fixed_norm_calls=norm,max_visible_groups=max_visible,
                missing_mixed_coverage=missing_mixed,accounting_failures=accounting,failed_comparisons=fail,
                gate_pass=passed and not missing_mixed)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);p.add_argument("records",type=Path);a=p.parse_args()
    try:r=validate(a.report,a.records)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID REPORT: "+str(e)+"\n")
    print(json.dumps(r,indent=2,allow_nan=False))
    sys.exit(0 if r["gate_pass"] else 2)
