"""Verify full paged scorer gate and each actual threshold dispatch."""
import argparse,hashlib,json,sys
from pathlib import Path
import check_qsa_indexer_canonical as base
ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/"experiments/qsa_threshold_paged_probe_v1.py"
REF=ROOT/"benchmarks/qsa-indexer-sm120/qsa_indexer_canonical_v1.json"
PARENT=ROOT/"experiments/qsa_indexer_canonical_probe_v1.py"
PROBE_SHA="e085aeb436a2d5fa109e0f7be37d16f4ba54dec7109dbb0a449ade003f3a69b2"
REF_SHA="2ceb53590d4e253415ebbfa83bad3d0ba29deff5d8be09e5fea8de586ccb3dc0"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def ishash(h):return isinstance(h,str) and len(h)==64 and all(x in "0123456789abcdef" for x in h)
def expected_runs():
    for name,_,_ in base.FIXTURES:
        for mode in ("prefill","decode"):
            for i in range(4):yield name,[i],mode,"reference",True
            for c in base.CONDITIONS:
                order=[3,2,1,0] if c=="reverse" else [0]*4 if c=="duplicate_target" else [0,1,2,3]
                yield name,order,mode,c,True
                if c=="batch":yield name,order,mode,c,False
def validate(directory):
    p=directory/"report.json";d=load(p);j=load(directory/"journal.json")
    prior=load(ROOT/"benchmarks/qsa-indexer-sm120/threshold-benchmark-v1/journal.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["identity"]==prior["identity"],"journal")
    req(j["prior_report_sha256"]==prior["report_sha256"] and sha(p)==j["report_sha256"] and sha(directory/"worker.log")==j["log_sha256"],"journal evidence")
    req(d["status"]=="completed" and d["threshold_worker_sha256"]==sha(WORKER) and d["threshold_sha256"]==PROBE_SHA,"candidate")
    req(sha(REF)==REF_SHA and sha(PARENT)==base.PROBE_SHA and sha(ROOT/"tools/check_qsa_indexer_canonical.py")=="7f465ba53fd4ea588f0971225e0fbd8041f3b3228ef535e17897aac3ae43c975","pinned references")
    summary=base.validate(d)
    old=load(REF);req(base.validate(old)["strict_gate"],"canonical reference gate")
    req(len(d["dispatch_runs"])==len(list(expected_runs()))==104,"run count")
    rows=chunks=cert=exact=controls=0;fail=[];batches={}
    for r,want in zip(d["dispatch_runs"],expected_runs()):
        name,order,mode,condition,active=want
        req((r["fixture"],r["order"],r["mode"],r["condition"],r["candidate"])==want,"actual dispatch identity")
        req(ishash(r["output_sha256"]),"run output digest")
        if not active:
            req(r["chunks"]==[] and r["output_sha256"]==batches[(name,mode)],"plain canonical scorer control")
            controls+=1;continue
        lengths=next(lens for k,lens,_ in base.FIXTURES if k==name)
        v=[]
        for i in order:
            v.extend([(j+1)//4 for j in range(lengths[i]-base.ROWS[i],lengths[i])] if mode=="prefill" else [lengths[i]//4])
        req([n for x in r["chunks"] for n in x["visible"]]==v and bool(r["chunks"]),"actual visible/chunk coverage")
        for x in r["chunks"]:
            n=x["rows"];w=x["width"]
            req(type(n) is int and 1<=n<=258 and type(w) is int and 1<=w<=4896 and x["prefill"] is (mode=="prefill"),"score geometry")
            req(len(x["visible"])==len(x["certificates"])==n and all(type(v) is int and 0<=v<=w for v in x["visible"]),"valid geometry")
            req(all(type(v) is int and v in (0,1) for v in x["certificates"]),"certificates")
            req(type(x["exact_rows"]) is int and 0<=x["exact_rows"]<=n and ishash(x["reference_sha256"]) and ishash(x["candidate_sha256"]),"comparison")
            req((x["exact_rows"]==n)==(x["reference_sha256"]==x["candidate_sha256"]),"output digest")
            if x["exact_rows"]!=n or x["certificates"]!=[1]*n:fail.append([name,mode,condition])
            rows+=n;chunks+=1;cert+=sum(x["certificates"]);exact+=x["exact_rows"]
        if condition=="batch":batches[(name,mode)]=r["output_sha256"]
    req(controls==8,"plain controls")
    req(summary["batch"]["query_rows"]==3096 and summary["cross_mode"]["query_rows"]==32 and summary["reference_samples"]==64,"original coverage")
    return dict(schema=1,identity=j["identity"],original_paged_gate=summary,actual_threshold_chunks=chunks,actual_threshold_rows=rows,
        exact_threshold_rows=exact,certified_rows=cert,plain_canonical_controls=controls,failures=fail,gate_pass=summary["strict_gate"] and not fail,
        limitations=["actual installed paged FP8 scorer with synthetic Q/K, not fused prepare or real model",
            "diagnostic synchronizations and certificate reads, not timed or graph safe as a serving integration",
            "candidate uses existing stable sort as same-score oracle; no runtime acceptance"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args();d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
