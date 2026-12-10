"""Recompute the V4 gate with only the expected budget changed, plus exact V4 parity.

No acceptance based on timing or generated IDs alone. The frozen V4 checker
is byte-pinned and reused without changing its archived source or results.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import check_qwen4_full_bi_v4_regression as v4
from check_qwen4_budget258_performance import validate as validate_performance
ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/"benchmarks/full-model-bi"
PARENT=ROOT/"tools/check_qwen4_full_bi_v4_regression.py"
PARENT_SHA="52c3c47ed07859bb18060333f17600f9fe79fc44fb76ebfaff28b675eb5c6d9b"
REF_REPORT_SHA="b84c1aa65162bee3fab719ab0c15f4143d2756280f96914f72199824d93289b6"
REF_RECORDS_SHA="a450687c5c8b2bc86fd7933847dac3b9e5439c9c8fd5055babce8971f9ca6df8"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def load(p):return json.loads(Path(p).read_bytes())

def budget_checker():
    require(sha(PARENT)==PARENT_SHA,"frozen validator source")
    source=PARENT.read_text(encoding="utf8")
    # Change the declared expected configuration, not the candidate evidence.
    # The same original checks, frozen comparisons and route accounting run.
    for a,b in (
        ("0<n<=256","0<n<=258"),
        ("total<=256","total<=258"),
        ("    old=load(v4s)","    old=load(v4s)\n    old['params']=dict(old['params'],max_num_batched_tokens=258)\n    old['actual_config']=dict(old['actual_config'],max_num_batched_tokens=258)"),
    ):
        require(source.count(a)==1,"validator transform anchor")
        source=source.replace(a,b)
    ns=dict(__name__="budget258_base_checker",__file__=str(PARENT))
    exec(compile(source,str(PARENT),"exec"),ns)
    return ns["validate"]

def compare_v4(candidate,reference):
    require(len(candidate)==len(reference)==583,"complete call count")
    comparisons=token_exact=output_exact=0
    failures=[];by_suite={}
    for r,old in zip(candidate,reference):
        require(all(r[k]==old[k] for k in ("suite","condition","names","limit","trial","forced","reference")),"V4 workload identity")
        require(len(r["outputs"])==len(old["outputs"])==len(r["names"]),"output count")
        counts=by_suite.setdefault(r["suite"],dict(comparisons=0,token_exact=0,output_exact=0))
        for name,a,b in zip(r["names"],old["outputs"],r["outputs"]):
            token=a["ids"]==b["ids"];exact=v4.same(a,b)
            comparisons+=1;token_exact+=token;output_exact+=exact
            counts["comparisons"]+=1;counts["token_exact"]+=token;counts["output_exact"]+=exact
            if not exact:failures.append([r["suite"],r["condition"],r["trial"],name])
    require(comparisons==1162,"cross-V4 coverage")
    return dict(comparisons=comparisons,token_exact=token_exact,output_exact=output_exact,by_suite=by_suite,failures=failures)

def validate(directory,performance_dir):
    perf=validate_performance(performance_dir)
    require(perf["pass_gate"] is True,"budget performance prerequisite")
    require(perf==load(performance_dir/"validation.json"),"performance summary mismatch")
    journal=load(directory/"journal.json")
    require(journal["schema"]==1 and journal["status"]=="completed" and journal["budget"]==258 and journal["identity"]==perf["identity"],"journal identity/status")
    require(journal["performance_report_sha256"]==perf["candidate_report_sha256"],"performance prerequisite digest")
    p=directory/"report.json";records=directory/"report_records.jsonl";log=directory/"worker.log"
    require(journal["returncode"]==0 and journal["completed_calls"]==583,"worker completion")
    require(sha(p)==journal["report_sha256"] and sha(records)==journal["records_sha256"] and sha(log)==journal["log_sha256"],"journal evidence hashes")
    d=load(p)
    require(d["budget_candidate"]==258 and d["budget_regression_worker_sha256"]==sha(ROOT/"experiments/qwen4_budget258_regression_v1.py"),"budget worker identity")
    require(d["resolved_scheduler"]==perf["resolved_scheduler"],"scheduler configuration drift")
    old_report=ARCHIVE/"qwen4_full_bi_v4_regression_v1.json"
    old_records=ARCHIVE/"qwen4_full_bi_v4_regression_v1_records.jsonl"
    require(sha(old_report)==REF_REPORT_SHA and sha(old_records)==REF_RECORDS_SHA,"V4 reference digests")
    old=load(old_report)
    require(d["params"]==dict(old["params"],max_num_batched_tokens=258) and d["actual_config"]==dict(old["actual_config"],max_num_batched_tokens=258),"single config delta")
    result=budget_checker()(p,records)
    actual=v4.rows(records);prior=v4.rows(old_records)
    cross=compare_v4(actual,prior)
    max_scheduled=max(sum(row[-1] for row in step) for r in actual for step in r["steps"])
    expanded_steps=sum(sum(row[-1] for row in step)>256 for r in actual for step in r["steps"])
    require(256<max_scheduled<=258 and expanded_steps>0,"no observed expanded-budget coverage")
    return dict(schema=1,identity=journal["identity"],budget=258,performance_report_sha256=perf["candidate_report_sha256"],
        resolved_scheduler=d["resolved_scheduler"],original_v4_gate=result,prior_v4_comparison=cross,
        max_scheduled_tokens=max_scheduled,expanded_budget_steps=expanded_steps,
        report_sha256=sha(p),records_sha256=sha(records),
        gate_pass=result["gate_pass"] and cross["output_exact"]==1162,
        limitations=["Eager only; V5 Graph remains at 256","returned Top-20 exactness, not full-vocabulary or task accuracy"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);p.add_argument("performance_dir",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:r=validate(a.directory,a.performance_dir)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID: "+str(e)+"\n")
    raw=(json.dumps(r,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode(),end="")
    sys.exit(0 if r["gate_pass"] else 2)
