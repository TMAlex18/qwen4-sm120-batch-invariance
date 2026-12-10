"""Independent V5 decode-only CUDA Graph smoke verification.

Python layer counters are evidence only for eager steps. Replay coverage is
verified separately through the actual model graph manager and scheduler rows.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

from check_regression import require
from check_qwen4_full_bi_v4_regression import same,validate_output
from build_qwen4_decode_graph_smoke_plan import build as build_plan,encode
import build_qwen4_bi_decode_graph_candidate as builder

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="38f80cdea663d420d4004e22c2121ae9d1a1897550b2aff8c901a7397b2bde9f"
PLAN_SHA="f1851de9e769211eff433d47ae69b7b605967d7a65b06a775d02b697a624e948"
V4_SHA="b84c1aa65162bee3fab719ab0c15f4143d2756280f96914f72199824d93289b6"
GRAPH_SOURCES={
    "vllm/config/vllm.py":"910c955ad2e3790a9ffa35f66f082a7c1e5494e42810417554cb9e5b1211bbd0",
    "vllm/config/compilation.py":"b01afa1c56d8e5c427e4423babd7640dd202a69dd084f4acdd1b010e30c86740",
    "vllm/v1/worker/gpu/model_runner.py":"6bf1ce97129055d0921ec5d232c29da25971e9d78c42242ae1b8cf7bcb43f331",
    "vllm/v1/worker/gpu/cudagraph_utils.py":"ea3a11353d004baa278570a4bebb9d9ed543d867df9a8d0bba1610500a0c457d",
}
METRIC_KEYS=("vllm:prefix_cache_queries","vllm:prefix_cache_hits","vllm:spec_decode_num_draft_tokens","vllm:spec_decode_num_accepted_tokens")

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def descriptor(n):return dict(mode="FULL",tokens=n,requests=n,uniform=1,ubatches=1)

def validate_steps(steps,replays,expected,tr):
    require(isinstance(steps,list) and bool(steps),"missing steps")
    require(isinstance(replays,list),"missing replay list")
    graph_ids=[]
    for r in replays:
        i=r["step"]
        require(type(i) is int and 0<=i<len(steps) and (not graph_ids or i>graph_ids[-1]),"replay order")
        require(r==dict(step=i,**descriptor(len(steps[i]))),"graph shape/padding")
        require(all(p>=q and n==1 for _,p,q,n in steps[i]),"non-decode replay")
        graph_ids.append(i)
    seen_graph=set(graph_ids);want_graph=[]
    state={};phases=Counter();eager_phases=Counter();widths=Counter()
    scheduled=multi=eager_rows=eager_comp=eager_visible=0
    graph_rows=graph_comp=page_open=competitive_boundary=graph_visible=0
    for i,step in enumerate(steps):
        require(isinstance(step,list) and 1<=len(step)<=4,"step width")
        seen=set();total=0;pre=dec=False
        for row in step:
            require(isinstance(row,list) and len(row)==4 and all(type(x) is int for x in row),"scheduler row")
            rid,prior,prompt,n=row
            require(rid>=0 and rid not in seen and 0<prompt<=16384 and 0<=prior<16384 and 0<n<=256,"scheduler range")
            seen.add(rid);total+=n;scheduled+=1;multi+=n>1
            if rid not in state:require(rid==len(state) and prior==0,"initial state")
            else:require(state[rid]==(prompt,prior),"state discontinuity")
            if prior<prompt:
                pre=True
                require(prior%64==0 and prior+n<=prompt and (not prior or n!=1),"prefill boundary")
                if prior+n<prompt:require(n%64==0 and prompt-prior-n>=2,"nonfinal alignment")
            else:
                dec=True;require(n==1,"non-spec decode width")
            require(prior+n<=16384,"context bound")
            state[rid]=(prompt,prior+n)
            comp=sum((prior+t+1)//4>512 for t in range(n))
            if i in seen_graph:
                graph_rows+=n;graph_comp+=comp;graph_visible=max(graph_visible,(prior+n)//4)
                page_open+=int(prior%1088==0)
                competitive_boundary+=int(prior==2051)
            else:
                eager_rows+=n;eager_comp+=comp;eager_visible=max(eager_visible,(prior+n)//4)
        require(total<=256,"step budget")
        phase="mixed" if pre and dec else "prefill" if pre else "decode"
        phases[phase]+=1
        if phase=="decode":want_graph.append(i)
        if i in seen_graph:widths[len(step)]+=1
        else:eager_phases[phase]+=1
    require(Counter(state.values())==Counter((p,p+g-1) for p,g in expected),"final state")
    require(tr.get("schedule_calls")==len(steps) and tr.get("scheduled_steps")==scheduled and tr.get("multi_token_steps",0)==multi,"scheduler counters")
    n=sum(eager_phases.values())
    route=(n>0 and graph_ids==want_graph and not tr.get("scheduler_other",0)
        and tr.get("gdn_calls")==tr.get("gdn_candidate")==tr.get("fixed_norm_calls")==30*n
        and all(tr.get("gdn_"+k,0)==30*eager_phases[k] for k in ("prefill","decode","mixed"))
        and tr.get("indexer_calls")==tr.get("indexer_candidate")==10*n
        and tr.get("ple_calls")==tr.get("ple_candidate")==n
        and tr.get("qsa_calls",0)>0 and tr.get("qsa_calls")==tr.get("qsa_fixed2")
        and tr.get("canonical_calls",0)>0 and tr.get("canonical_rows")==10*eager_rows
        and tr.get("competitive_rows",0)==10*eager_comp and tr.get("max_visible_groups",0)==eager_visible)
    return route,dict(phases),dict(eager_phases),dict(widths),dict(graph_rows=graph_rows,
        competitive_graph_rows=graph_comp,graph_page_open_rows=page_open,
        graph_competitive_boundary_rows=competitive_boundary,max_graph_visible_groups=graph_visible)

def validate(report_path,records_path):
    d=load(report_path)
    require(d.get("status")=="completed" and "error" not in d,"incomplete run")
    require(d["probe_sha256"]==PROBE_SHA and d["plan_sha256"]==PLAN_SHA,"probe/plan digest")
    require(d["installed_source_unchanged"] is True and d["graph_sources"]==GRAPH_SOURCES,"source integrity")
    path=ROOT/"benchmarks/full-model-bi/qwen4_full_bi_v4_regression_v1.json"
    require(sha(path)==V4_SHA,"prior V4 report digest")
    old=load(path)
    require(all(d[k]==old[k] for k in ("checkpoint_revision","cases_sha256","device","torch","cuda","dependencies")),"runtime identity")
    with tempfile.TemporaryDirectory() as tmp:
        manifest=builder.build(Path(tmp)/"overlay")
    require(d["overlay"]==manifest["files"] and d["dependencies"]==manifest["dependencies"],"V5 overlay")
    changed=[k for k in d["overlay"] if d["overlay"][k]!=old["overlay"][k]]
    require(changed==[builder.REL],"only policy change permitted")
    params=dict(old["params"],enforce_eager=False,compilation_config={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",
        "prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4]})
    params["additional_config"]=dict(params["additional_config"],qwen4_sm120_bi_decode_graph=True)
    require(d["params"]==params,"serving parameter change")
    config=dict(old["actual_config"],graph="FULL_DECODE_ONLY",decode_graph_optin=True,compilation_mode=0,
        prefill_capture_sizes=[],decode_capture_sizes=[1,2,3,4],breakable_graph=False)
    require(d["actual_config"]==config,"resolved config")
    full=[descriptor(i) for i in (1,2,3,4)]
    require(d["captured_graphs"]==full and d["capture_observations"] and d["capture_observations"][-1]==full,"capture coverage")
    for obs in d["capture_observations"]:
        require(obs and obs==sorted(obs,key=lambda x:x["tokens"]) and len({x["tokens"] for x in obs})==len(obs)
                and all(x in full for x in obs),"capture observation")
    plan=build_plan();require(hashlib.sha256(encode(plan)).hexdigest()==PLAN_SHA,"reconstructed plan")
    prompts=plan["prompts"];calls=plan["calls"]
    require(d["prompt_lengths"]=={k:len(v) for k,v in prompts.items()},"prompt lengths")
    require(d["prompt_sha256"]=={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()},"prompt digests")
    require(d["records_bytes"]==Path(records_path).stat().st_size and d["records_sha256"]==sha(records_path),"records digest")
    rows=[]
    with Path(records_path).open(encoding="utf-8") as f:
        for line in f:
            require(line.endswith("\n"),"partial JSONL")
            rows.append(json.loads(line))
    require(len(rows)==len(calls)==d["plan_count"]==d["completed_calls"]==28,"call coverage")
    summary=Counter();phases=Counter();eager=Counter();widths=Counter();coverage=Counter()
    accounting=[];failed=[];route_count=0
    for row,call in zip(rows,calls):
        require(all(row[k]==v for k,v in call.items() if k!="expected"),"call identity")
        names=call["names"];n=call["limit"];label=call["condition"];trial=call["trial"];suite=call["suite"]
        require(len(row["outputs"])==len(row["checks"])==len(names),"output count")
        require(type(row["elapsed"]) in (float,int) and math.isfinite(row["elapsed"]) and row["elapsed"]>0,"elapsed")
        require(all(type(v) is int and v>=0 for v in row["trace"].values()),"trace schema")
        require(all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in row["metrics"].values()),"metric schema")
        for o in row["outputs"]:validate_output(o,n,call["forced"])
        route,p,e,w,c=validate_steps(row["steps"],row["graph_replays"],
            [(len(prompts[k]),len(o["ids"])) for k,o in zip(names,row["outputs"])],row["trace"])
        phases.update(p);eager.update(e);widths.update(w)
        maxv=max(coverage["max_graph_visible_groups"],c.pop("max_graph_visible_groups"))
        coverage.update(c);coverage["max_graph_visible_groups"]=maxv
        route_count+=route
        m=row["metrics"];single=suite=="frozen" and n==1
        nocache=all(m.get(k,0)==0 for k in METRIC_KEYS)
        one=not single or (m.get("iterations")==1 and row["trace"].get("schedule_calls")==1
            and m.get("iteration_tokens")==sum(len(prompts[k]) for k in names)+len(names) and len(row["steps"])==1)
        require(row["route_ok"] is route and row["no_cache_or_spec"] is nocache and row["one_iteration_verified"] is one,"accounting verdict")
        if not route or not nocache or not one:accounting.append([suite,label,trial])
        for k,o,ref,z in zip(names,row["outputs"],call["expected"],row["checks"]):
            validate_output(ref,n,call["forced"])
            want=dict(name=k,token_exact=o["ids"]==ref["ids"],output_exact=same(o,ref))
            require(want==z,"output comparison verdict")
            summary.update(dict(comparisons=1,token_exact=int(want["token_exact"]),output_exact=int(want["output_exact"])))
            if not want["output_exact"]:failed.append([label,trial,k])
    require(dict(summary)==d["summary"] and summary["comparisons"]==62 and failed==d["failed"],"summary")
    require(accounting==d["accounting_failures"] and {str(k):v for k,v in sorted(widths.items())}==d["replay_widths"],"accounting totals")
    worker=not accounting and not failed and set(widths)=={1,2,3,4}
    require(d["pass_gate"] is worker,"worker verdict")
    coverage_ok=(eager.get("mixed",0)>0 and coverage["competitive_graph_rows"]>0 and coverage["graph_page_open_rows"]>0
        and coverage["graph_competitive_boundary_rows"]>0 and coverage["max_graph_visible_groups"]==4095)
    return dict(**summary,verified_calls=len(rows),route_exact_calls=route_count,
        captured_graphs=full,graph_replay_steps=sum(widths.values()),replay_widths=dict(widths),
        scheduler_phases=dict(phases),eager_phases=dict(eager),**coverage,
        coverage_pass=coverage_ok,failed=failed,accounting_failures=accounting,gate_pass=worker and coverage_ok)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);p.add_argument("records",type=Path);a=p.parse_args()
    try:r=validate(a.report,a.records)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID REPORT: "+str(e)+"\n")
    print(json.dumps(r,indent=2,allow_nan=False))
    sys.exit(0 if r["gate_pass"] else 2)
