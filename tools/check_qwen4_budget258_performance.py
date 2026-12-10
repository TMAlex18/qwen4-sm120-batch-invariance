"""Independent check of the 258-token Eager configuration candidate.

Keep original benchmark checker immutable; enforce exact source, schedule,
sample identities, and all generated token sequences against its archive.
"""
import argparse,hashlib,json,sys,tempfile
from collections import defaultdict
from pathlib import Path
import audit_qwen4_scheduler_budget as replay
import check_qwen4_warmed_performance as base
import build_qwen4_bi_long_candidate as v4
ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/"benchmarks/performance-sm120/g4-r2-20261210"
REPLAY=ROOT/"benchmarks/performance-sm120/qwen4_scheduler_budget_replay_v1.json"
REPLAY_SHA="8f01f7ef0d124da35f569bddc6b0591b6f51d03193108cf5f0721939db58d8e4"
def read(p):return json.loads(Path(p).read_bytes())
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def expected_outputs(report):
    out={}
    for s in report["warmups"]+report["samples"]:
        for r in s["requests"]:
            k=(r["name"],r["generated_tokens"]);ids=tuple(r["ids"])
            require(k not in out or out[k]==ids,"reference output mismatch")
            out[k]=ids
    require(len(out)==23,"reference output coverage")
    return out
def check_steps(sample,profile,plan,policy,adaptive):
    lengths=[len(plan["prompts"][k]) for k in profile["prompts"]]
    expected=replay.simulate(lengths,profile["output_tokens"],258,bi=True,adaptive=adaptive,limit_prefill=policy.limit_prefill)
    require(sample["replays"]==[],"unexpected graph replay")
    # Exact schedule comparison checks ordering, continuity, budgets and final state.
    require(sample["steps"]==expected,"actual scheduler differs from frozen bounded replay: "+profile["name"])
    return replay.summarize(expected,258)
def validate(directory):
    plan=base.build();require(hashlib.sha256(base.encode(plan)).hexdigest()==base.PLAN_SHA,"plan hash")
    require(sha(REPLAY)==REPLAY_SHA,"CPU replay evidence hash")
    modeled=read(REPLAY)
    journal=read(directory/"journal.json");old_journal=read(ARCHIVE/"supervisor.json")
    require(journal["schema"]==1 and journal["status"]=="completed" and journal["identity"]==old_journal["identity"] and journal["budget"]==258,"journal/device")
    row=journal["run"];p=directory/"bi_eager.json";log=directory/"bi_eager.log"
    require(row["status"]=="completed" and row["returncode"]==0 and row["completed_timed"]==70,"worker status")
    require(sha(p)==row["report_sha256"] and sha(log)==row["log_sha256"],"report/log digest")
    ref_path=ARCHIVE/"bi_eager.json";ref=read(ref_path)
    require(sha(ref_path)==next(r["report_sha256"] for r in old_journal["runs"] if r["mode"]=="bi_eager"),"reference report")
    require(modeled["source_reports"]["bi_eager"]==sha(ref_path),"replay reference")
    d=read(p)
    require(d["schema"]==1 and d["status"]=="completed" and "error" not in d and d["mode"]=="bi_eager","run status")
    require(d["budget_candidate"]==258 and d["budget_worker_sha256"]==sha(ROOT/"experiments/qwen4_budget258_performance_v1.py"),"worker hash")
    for k in ("probe_sha256","plan_sha256","checkpoint_revision","reference_overlay","dependencies","metric_sources","device","torch","cuda","global_bi","cpu_threads"):
        require(d[k]==ref[k],"reference drift "+k)
    require(d["global_bi"] is True and d["installed_source_unchanged"] is True and d["imports_verified"] is True,"source/BI")
    require(d["params"]==dict(ref["params"],max_num_batched_tokens=258),"explicit config delta")
    require(d["actual_config"]==dict(ref["actual_config"],max_num_batched_tokens=258),"resolved config delta")
    require(not d["captures"] and base.finite(d["load_seconds"],True),"graph/load")
    resolved=d["resolved_scheduler"];adaptive=resolved["long_prefill_token_threshold_adaptive"]
    require(type(adaptive) is bool and resolved["max_num_scheduled_tokens"] in (None,258),"effective budget")
    require(d["completed_timed"]==70 and len(d["samples"])==70 and len(d["warmups"])==28,"sample counts")
    refs=expected_outputs(ref);seen=set();exact=0;total=0;fails=[];audits={};timed=defaultdict(list)
    def check_sample(sample,profile,audited):
        nonlocal exact,total
        if audited:
            require("steps" in sample and "replays" in sample,"missing audit")
            sample0={k:v for k,v in sample.items() if k not in ("steps","replays")}
        else:sample0=sample
        base.sample_check(sample0,profile,plan,False,"bi_eager")
        for r in sample["requests"]:
            key=(r["name"],r["generated_tokens"]);seen.add(key);total+=1
            require(key in refs,"unknown sequence group")
            if tuple(r["ids"])==refs[key]:exact+=1
            else:fails.append(list(key))
    with tempfile.TemporaryDirectory() as t:
        folder=Path(t)/"v4";manifest=v4.build(folder)
        require(d["reference_overlay"]==manifest["files"] and d["dependencies"]==manifest["dependencies"],"overlay rebuild")
        policy=replay.load_policy(folder/replay.POLICY)
        require(sha(folder/replay.POLICY)==modeled["policy_sha256"],"policy digest")
        for j,s in enumerate(d["warmups"]):
            rep,idx=divmod(j,14);profile=plan["profiles"][idx]
            require(s["repeat"]==rep,"warmup order")
            check_sample(s,profile,rep==0)
            if rep==0:
                a=check_steps(s,profile,plan,policy,adaptive)
                old=next(r for r in modeled["profiles"] if r["profile"]==profile["name"])
                prediction=next(r for r in old["counterfactual_bi"] if r["budget"]==258)
                require(a==prediction["adaptive" if adaptive else "static"],"counterfactual digest")
                audits[profile["name"]]=dict(candidate=a,reference=old["observed"]["bi_eager"])
        for j,s in enumerate(d["samples"]):
            rnd,pos=divmod(j,14);profile=plan["profiles"][plan["orders"][rnd][pos]]
            require(s["round"]==rnd and s["order"]==pos,"timed order")
            check_sample(s,profile,False);timed[profile["name"]].append(s)
    require(seen==set(refs),"output group coverage")
    require(len(audits)==14 and len(timed)==14,"profile coverage")
    require([t["phase"] for t in d["telemetry"]]==["before_load","after_load"]+[q for _ in range(5) for q in ("round_start","round_end")],"telemetry order")
    require(all("RTX PRO 6000" in t["gpu"]["name"] for t in d["telemetry"]),"GPU telemetry")
    lines=log.read_text(encoding="utf8",errors="replace").splitlines()
    start=[i for i,l in enumerate(lines) if l.startswith("PERF_WARM bi_eager 1 ")]
    end=[i for i,l in enumerate(lines) if l.startswith("PERF_TIMED bi_eager ")]
    require(len(start)==14 and len(end)==70 and start[-1]<end[0],"log coverage")
    warnings=[l for l in lines[start[-1]+1:end[-1]+1] if "JIT compilation during inference" in l]
    metrics={k:base.aggregate(v) for k,v in timed.items()}
    old=read(ARCHIVE/"validation.json")["reports"]["bi_eager"]["profile_metrics"]
    ratios={}
    for k,v in metrics.items():
        r=old[k]
        ratios[k]={metric:v[metric]["median"]/r[metric]["median"] for metric in ("wall_seconds","output_tps","input_tps_e2e","ttft_ms","tpot_ms") if v[metric] is not None}
    return dict(schema=1,scope="same-device but non-contemporaneous Eager budget comparison",identity=journal["identity"],resolved_scheduler=resolved,
        profile_metrics=metrics,ratios_candidate_over_reference=ratios,audits=audits,
        sequence_comparisons=total,exact_sequences=exact,exact_groups=len(seen-{tuple(k) for k in fails}),
        groups=len(seen),divergent_groups=[list(k) for k in sorted({tuple(x) for x in fails})],
        timed_jit_warnings=len(warnings),warnings=warnings[:10],telemetry=d["telemetry"],
        load_seconds=d["load_seconds"],reference_report_sha256=sha(ref_path),candidate_report_sha256=sha(p),
        pass_gate=not fails and not warnings,
        limitations=["reference measured earlier on same GPU and boot; no contemporaneous paired control; thermal/clock drift possible",
            "sequence parity only; full returned Top-20 regression remains required",
            "no change to Graph policy; no new kernel or feature claimed"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:r=validate(a.directory)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID OR INCOMPLETE: "+str(e)+"\n")
    raw=(json.dumps(r,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode(),end="")
    sys.exit(0 if r["pass_gate"] else 2)
