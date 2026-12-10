"""Validate the 514-call frozen workload and the 18-call real mixed-step gate."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys

from check_regression import make_plan, validate_output, exact_output, summarize, require

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="896a4bd7dc0dddf220bc044e9782d8990e58079725621ce85efbd91524fd8189"
CASES_SHA="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"
SMOKE_SHA="2dbabd3bd6062e6c70f593e68b2e9c5be3b0c64b974c578a98f9af51d60b04e3"
METRIC_KEYS=("vllm:prefix_cache_queries","vllm:prefix_cache_hits",
             "vllm:spec_decode_num_draft_tokens","vllm:spec_decode_num_accepted_tokens")
ROUTES=(("qsa_calls","qsa_fixed2"),("gdn_calls","gdn_candidate"),
        ("indexer_calls","indexer_candidate"),("ple_calls","ple_candidate"))

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def load(path):return json.loads(Path(path).read_bytes())

def plan_for(cases):
    prompts={x["name"]:list(x["ids"]) for x in cases}
    frozen=make_plan(cases)
    f=[("frozen",label,names,n,trial) for (label,trial),(names,n) in frozen.items()]
    random.Random(20261205).shuffle(f)
    seed=prompts["arithmetic"];filler=[x for x in seed if 0<=x<248000]
    for n in (193,257,513,961):
        extra=n-len(seed)
        prompts[f"mixed_long_{n}"]=(filler*((extra+len(filler)-1)//len(filler)))[:extra]+seed
    short=["arithmetic","science_en"]
    longs=[f"mixed_long_{n}" for n in (193,257,513,961)]
    m=[("mixed_ref/"+k,[k],16,1) for k in short+longs]
    for i,k in enumerate(longs):
        s=short[i%2]
        m.extend([("mixed_pair/"+s+"/"+k,[s,k],16,1),("mixed_pair/"+k+"/"+s,[k,s],16,1)])
    m.extend([("mixed_quad/a",[short[0],longs[0],short[1],longs[2]],16,1),
        ("mixed_quad/a_reverse",[longs[2],short[1],longs[0],short[0]],16,1),
        ("mixed_quad/b",[short[0],longs[1],short[1],longs[3]],16,1),
        ("mixed_quad/b_reverse",[longs[3],short[1],longs[1],short[0]],16,1)])
    return prompts,[("mixed",*row) for row in m]+f

def validate_steps(steps, expected, trace, budget=256):
    """Recompute scheduler progression, alignment and actual mixed-mode counts.

    Each expected item is (prompt_length, generated_length). Request ordinals
    are anonymized in first-scheduled order, so compare the final multiset.
    """
    require(isinstance(steps,list) and bool(steps),"missing scheduler steps")
    state={}
    phase=Counter()
    scheduled=multi=0
    for step in steps:
        require(isinstance(step,list) and 0<len(step)<=4,"invalid schedule step")
        seen=set();total=0;pre=dec=False
        for row in step:
            require(isinstance(row,list) and len(row)==4 and all(type(v) is int for v in row),"invalid scheduler row")
            rid,prior,prompt,n=row
            require(rid>=0 and rid not in seen and 0<prompt<=1024 and 0<=prior<1024 and 0<n<=budget,"invalid scheduler coordinates")
            seen.add(rid);total+=n;scheduled+=1;multi+=n>1
            if rid not in state:
                require(rid==len(state) and prior==0,"invalid initial ordinal/state")
            else:
                require(state[rid]==(prompt,prior),"scheduler state discontinuity")
            if prior<prompt:
                pre=True
                require(prior%64==0 and prior+n<=prompt,"invalid prefill boundary")
                require(not prior or n!=1,"single-token resumed prefill")
                if prior+n<prompt:
                    require(n%64==0 and prompt-prior-n>=2,"unaligned or one-token residual prefill")
            else:
                dec=True;require(n==1,"non-spec decode width")
            require(prior+n<=1024,"context bound exceeded")
            state[rid]=(prompt,prior+n)
        require(total<=budget,"step exceeds token budget")
        phase["mixed" if pre and dec else "prefill" if pre else "decode"]+=1
    require(Counter(state.values())==Counter((p,p+n-1) for p,n in expected),"request/token accounting mismatch")
    require(trace.get("schedule_calls")==len(steps) and trace.get("scheduled_steps")==scheduled
            and trace.get("multi_token_steps",0)==multi,"scheduler trace mismatch")
    # The pinned checkpoint has 30 GDN, ten QSA/indexer and one PLE layer.
    require(trace.get("gdn_calls")==30*len(steps),"GDN layer coverage")
    require(trace.get("indexer_calls")==10*len(steps) and trace.get("ple_calls")==len(steps),"indexer/PLE layer coverage")
    for k in ("mixed","prefill","decode"):
        require(trace.get("gdn_"+k,0)==30*phase[k],"GDN phase mismatch: "+k)
    return dict(phase)

def validate(report_path,records_path):
    d=load(report_path)
    require(d.get("status")=="completed" and "error" not in d,"run incomplete")
    require(d["probe_sha256"]==PROBE_SHA and d["cases_sha256"]==CASES_SHA,"probe/case fingerprint")
    require(d["installed_source_unchanged"] is True,"installed source integrity")
    require("RTX PRO 6000" in d["device"],"hardware")
    smoke=ROOT/"benchmarks/full-model-bi/qwen4_full_bi_smoke_v2.json"
    require(sha(smoke)==SMOKE_SHA,"prior smoke fingerprint")
    old=load(smoke)
    import tempfile
    import build_qwen4_bi_norm_candidate as builder
    with tempfile.TemporaryDirectory() as tmp:
        manifest=builder.build(Path(tmp)/"overlay")
    require(d["overlay"]==manifest["files"] and d["dependencies"]==manifest["dependencies"]
            and d["checkpoint_revision"]==old["checkpoint_revision"],"runtime/checkpoint mismatch")
    prior_path=ROOT/"benchmarks/full-model-bi/qwen4_full_bi_regression_v1_records.jsonl"
    require(sha(prior_path)=="31af734de9897685bc259b48d95503d20536e3246ef58cf04862b1e0feabf61e","prior regression fingerprint")
    prior_rows=[json.loads(line) for line in prior_path.read_text(encoding="utf-8").splitlines()]
    require(len(prior_rows)==532,"prior regression coverage")
    require(d["params"]==old["params"] and d["actual_config"]==old["actual_config"],"serving configuration changed")
    require(d["records_bytes"]==records_path.stat().st_size and sha(records_path)==d["records_sha256"],"records hash/size mismatch")
    require(d["completed_calls"]==532 and d["completed_by_suite"]==d["plan_counts"]=={"frozen":514,"mixed":18},"coverage")
    path=ROOT/"benchmarks/baseline/cases.json";require(sha(path)==CASES_SHA,"frozen cases hash")
    prompts,plan=plan_for(load(path))
    require(d["prompt_lengths"]=={k:len(v) for k,v in prompts.items()},"prompt lengths")
    require(d["prompt_sha256"]=={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()},"prompt hashes")
    rows=[]
    with records_path.open(encoding="utf-8") as f:
        for line in f:
            require(line.endswith("\n"),"partial record")
            rows.append(json.loads(line))
    require(len(rows)==len(plan)==532,"record count")
    frozen={};mixed_refs={};mixed_rows=[];accounting=[];coverage_fail=[];phase_totals=Counter()
    route_count=0;single_count=0;norm_calls=0
    previous_serial=Counter()
    for r,old_row,(suite,label,names,n,trial) in zip(rows,prior_rows,plan):
        require((r["suite"],r["condition"],r["names"],r["limit"],r["trial"])==(suite,label,names,n,trial),"plan identity/order: "+label)
        require((old_row["suite"],old_row["condition"],old_row["names"],old_row["limit"],old_row["trial"])==(suite,label,names,n,trial),"prior workload identity")
        require(len(r["outputs"])==len(names),"output cardinality")
        if len(names)==1:
            previous_serial["total"]+=1
            a,b=r["outputs"][0],old_row["outputs"][0]
            previous_serial["token_exact"]+=a["ids"]==b["ids"]
            previous_serial["output_exact"]+=exact_output(a,b) and a["finish"]==b["finish"]
        require(type(r["elapsed"]) in (int,float) and math.isfinite(r["elapsed"]) and r["elapsed"]>=0,"elapsed")
        for out in r["outputs"]:
            validate_output(out,n)
            require(isinstance(out["text"],str) and isinstance(out["finish"],str),"output schema")
            if suite=="mixed":require(len(out["ids"])==n,"forced generation length")
        tr=r["trace"];m=r["metrics"]
        require(all(type(v) is int and v>=0 for v in tr.values()),"invalid trace")
        require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in m.values()),"invalid metric")
        route=(all(tr.get(k,0)>0 and tr.get(k)==tr.get(v) for k,v in ROUTES)
               and tr.get("fixed_norm_calls",0)==tr.get("gdn_calls")
               and tr.get("schedule_calls",0)>0 and not tr.get("scheduler_other",0))
        nocache=all(m.get(k,0)==0 for k in METRIC_KEYS)
        single=n==1 and suite=="frozen"
        one=(not single or (m.get("iterations")==1 and tr.get("schedule_calls")==1
              and m.get("iteration_tokens")==sum(len(prompts[k]) for k in names)+len(names)
              and len(r["steps"])==1))
        require(r["route_ok"] is route and r["no_cache_or_spec"] is nocache and r["one_iteration_verified"] is one,"reported accounting verdict")
        phase=validate_steps(r["steps"],[(len(prompts[k]),len(out["ids"])) for k,out in zip(names,r["outputs"])],tr)
        require(tr.get("fixed_norm_calls")==30*len(r["steps"]),"fixed norm layer coverage")
        norm_calls+=tr["fixed_norm_calls"]
        phase_totals.update(phase)
        route_count+=route;single_count+=single and one
        if not route or not nocache or not one:accounting.append([suite,label,trial])
        if suite=="frozen":
            key=(label,trial);require(key not in frozen,"duplicate frozen condition");frozen[key]=r
        elif label.startswith("mixed_ref/"):
            require(len(names)==1 and names[0] not in mixed_refs,"mixed reference")
            mixed_refs[names[0]]=r["outputs"][0]
        else:
            if not phase.get("mixed",0):coverage_fail.append(label)
            mixed_rows.append(r)
    require(accounting==d["accounting_failures"],"accounting failure list mismatch")
    require(len(frozen)==514 and sum(len(r["outputs"]) for r in frozen.values())==1021,"frozen coverage")
    require(sum(r["limit"]==1 for r in frozen.values())==466,"single-token coverage")
    fs=summarize(frozen)
    frozen_ok=(all(x["exact_top20"]==x["n"]==x["top1"] for x in fs["single_token"].values())
              and fs["long_generation_vs_serial"]["exact_output"]==fs["long_generation_vs_serial"]["n"]
              and fs["repeated_conditions"]["exact_output"]==fs["repeated_conditions"]["n"])
    require(len(mixed_refs)==6 and len(mixed_rows)==12,"mixed coverage")
    mixed_exact=mixed_token=0;fail=[]
    for r in mixed_rows:
        for name,out in zip(r["names"],r["outputs"]):
            ref=mixed_refs[name]
            mixed_token+=out["ids"]==ref["ids"]
            same=exact_output(ref,out) and ref["finish"]==out["finish"]
            mixed_exact+=same
            if not same:fail.append([r["condition"],name])
    mixed_count=sum(len(r["outputs"]) for r in mixed_rows)
    require(mixed_count==32,"mixed comparison count")
    result=dict(frozen=fs,frozen_gate=frozen_ok,mixed=dict(calls=len(mixed_rows),comparisons=mixed_count,
        exact_token_ids=mixed_token,exact_output=mixed_exact,missing_mixed_coverage=coverage_fail,failed_comparisons=fail),
        verified_single_iteration_calls=single_count,route_exact_calls=route_count,scheduler_phases=dict(phase_totals),
        fixed_norm_calls=norm_calls,prior_v2_singleton_comparisons=dict(previous_serial),
        accounting_failures=accounting,observed_batch_invariance=frozen_ok and mixed_exact==mixed_count and not coverage_fail and not accounting)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path);p.add_argument("records",type=Path);a=p.parse_args()
    try:result=validate(a.report,a.records)
    except (OSError,ValueError,KeyError,TypeError) as e:p.exit(1,"INVALID RUN: "+str(e)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(0 if result["observed_batch_invariance"] else 2)
