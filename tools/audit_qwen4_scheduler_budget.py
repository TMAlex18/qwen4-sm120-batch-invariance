"""Replay the restricted all-arrived, synchronous, no-preemption scheduling model.

Validate the abstraction against every archived Eager warmup-0 step before
reporting counterfactual budgets. This is not an implementation of the full
vLLM scheduler and is not GPU performance/correctness evidence.
"""
import argparse,hashlib,importlib.util,json,tempfile
from pathlib import Path
from collections import Counter
import build_qwen4_bi_long_candidate as v4
from build_qwen4_performance_plan import build as benchmark_plan,encode as encode_plan
from check_qwen4_warmed_performance import sample_check

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/"benchmarks/performance-sm120/g4-r2-20261210"
POLICY="vllm/v1/qwen4_bi.py"
MODES=("off_eager","bi_eager")
BUDGETS=(256,257,258,260,320,384)
PLAN_SHA="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56"
def digest(raw):return hashlib.sha256(raw).hexdigest()
def sha(p):return digest(Path(p).read_bytes())
def encode(x):return (json.dumps(x,indent=2,allow_nan=False)+"\n").encode()
def load_policy(p):
    spec=importlib.util.spec_from_file_location("replay_v4_policy",p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def simulate(lengths,g,budget,*,bi,adaptive,limit_prefill,cap=128):
    # Only simultaneous arrivals, no more than four requests, uniform forced
    # output length, no KV allocation failures, spec, cache or async scheduling.
    if not (1<=len(lengths)<=4 and 1<=g and 65<=budget<=1024 and cap>=65 and
            all(type(q) is int and q>=1 and q+g<=16384 for q in lengths)):
        raise ValueError("unsupported replay geometry")
    computed=[0]*len(lengths);active=list(range(len(lengths)));steps=[]
    while active:
        left=budget;step=[]
        threshold=budget if len(active)==1 else max(cap,budget//len(active)) if adaptive else cap
        for rid in active:
            q=lengths[rid];p=computed[rid];want=min(q-p if p<q else 1,left,threshold)
            n=limit_prefill(p,q,want) if bi else want
            if n:
                assert 0<n<=want
                step.append([rid,p,q,n]);computed[rid]+=n;left-=n
        if not step:raise ValueError("replay made no progress")
        steps.append(step)
        active=[rid for rid in active if computed[rid]<lengths[rid]+g-1]
    assert computed==[q+g-1 for q in lengths]
    return steps

def phase(step):
    pre=any(p<q for _,p,q,n in step);dec=any(p>=q for _,p,q,n in step)
    return "mixed" if pre and dec else "prefill" if pre else "decode"

def summarize(steps,budget):
    out={}
    for ph in ("prefill","mixed","decode"):
        rows=[s for s in steps if phase(s)==ph]
        hist=Counter(sum(n for _,p,q,n in s) for s in rows)
        pre=sum(n for s in rows for _,p,q,n in s if p<q)
        dec=sum(n for s in rows for _,p,q,n in s if p>=q)
        capacity=budget*len(rows)
        out[ph]=dict(steps=len(rows),prefill_tokens=pre,decode_tokens=dec,
            scheduled_tokens=pre+dec,unused_slots=capacity-pre-dec,
            utilization=(pre+dec)/capacity if capacity else None,
            scheduled_tokens_histogram={str(k):v for k,v in sorted(hist.items())})
    return dict(total_steps=len(steps),total_tokens=sum(r["scheduled_tokens"] for r in out.values()),
        phases=out,trace_sha256=digest(encode(steps)))

def build():
    journal=json.loads((ARCHIVE/"supervisor.json").read_bytes())
    assert journal["status"]=="completed"
    report_hashes={m:sha(ARCHIVE/(m+".json")) for m in MODES}
    assert all(report_hashes[m]==next(r["report_sha256"] for r in journal["runs"] if r["mode"]==m) for m in MODES)
    reports={m:json.loads((ARCHIVE/(m+".json")).read_bytes()) for m in MODES}
    plan=benchmark_plan();assert digest(encode_plan(plan))==PLAN_SHA
    with tempfile.TemporaryDirectory() as tmp:
        overlay=Path(tmp)/"v4";manifest=v4.build(overlay)
        p=overlay/POLICY;policy_hash=sha(p)
        assert policy_hash==manifest["files"][POLICY]["candidate"]
        policy=load_policy(p)
        for mode,d in reports.items():
            assert d["status"]=="completed" and d["plan_sha256"]==PLAN_SHA
            assert d["reference_overlay"]==manifest["files"] and d["dependencies"]==manifest["dependencies"]
            assert d["global_bi"] is (mode=="bi_eager")
            a=d["actual_config"]
            assert a["max_num_batched_tokens"]==256 and a["max_num_seqs"]==4 and a["long_prefill_token_threshold"]==128
            assert a["graph"]=="NONE" and not a["prefix_caching"] and not a["async_scheduling"] and a["speculative_config"] is None
        rows=[];checks=0
        for profile in plan["profiles"]:
            name=profile["name"];g=profile["output_tokens"];lengths=[len(plan["prompts"][k]) for k in profile["prompts"]]
            actual={}
            for mode,d in reports.items():
                sample=next(s for s in d["warmups"] if s["repeat"]==0 and s["profile"]==name)
                sample_check(sample,profile,plan,True,mode)
                steps=sample["steps"]
                for adaptive in (False,True):
                    model=simulate(lengths,g,256,bi=mode=="bi_eager",adaptive=adaptive,limit_prefill=policy.limit_prefill)
                    assert model==steps,(mode,name,adaptive)
                    checks+=1
                actual[mode]=summarize(steps,256)
            candidate=[]
            for budget in BUDGETS:
                static=simulate(lengths,g,budget,bi=True,adaptive=False,limit_prefill=policy.limit_prefill)
                dynamic=simulate(lengths,g,budget,bi=True,adaptive=True,limit_prefill=policy.limit_prefill)
                a=summarize(static,budget);b=summarize(dynamic,budget)
                assert a["total_tokens"]==b["total_tokens"]==actual["bi_eager"]["total_tokens"]
                candidate.append(dict(budget=budget,static=a,adaptive=b,exact_trace_across_cap_modes=static==dynamic))
            rows.append(dict(profile=name,prompt_lengths=lengths,generation=g,observed=actual,counterfactual_bi=candidate))
        assert checks==56
    return dict(schema=1,scope="CPU scheduling abstraction, validated only on frozen all-arrived non-spec workloads",
        source_reports=report_hashes,source_journal_sha256=sha(ARCHIVE/"supervisor.json"),
        policy_sha256=policy_hash,benchmark_plan_sha256=PLAN_SHA,observed_traces=28,
        exact_trace_replay_checks=checks,profiles=rows,
        limitations=["static and adaptive prefill cap both reproduce the baseline; the archived actual config does not record that flag",
            "counterfactuals are not actual scheduler executions; no allocation, starvation, arrival, preemption or general serving proof",
            "token budget utilization is not GPU utilization or latency",
            "V5 decode Graph policy explicitly requires a 256-token budget; do not enable 258 Graph without a separate policy and correctness gate",
            "258 is an unvalidated Eager config candidate, not an accepted V4/V5 change"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    data=build();raw=encode(data)
    with a.output.open("xb") as f:f.write(raw)
    print("SCHEDULER_REPLAY",data["observed_traces"],data["exact_trace_replay_checks"],digest(raw))
