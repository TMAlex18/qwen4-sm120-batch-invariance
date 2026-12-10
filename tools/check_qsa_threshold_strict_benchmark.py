"""Independent verification of the isolated warmed selector benchmark."""
import argparse,hashlib,importlib.util,json,math,statistics,sys
from pathlib import Path
import build_qsa_threshold_bench_plan as plan
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
import qsa_threshold_strict_benchmark_v1 as w
WORKER=ROOT/"experiments/qsa_threshold_strict_benchmark_v1.py"
PLAN=ROOT/"benchmarks/qsa-indexer-sm120/qsa_threshold_bench_plan_v1.json"
PLAN_SHA="f8909ffa53efc42b759f81d4012ba54c2e837c68b727cf24bd5668c45b50ab9e"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def evidence(e,n,h,name,vis):
    req(type(e["exact_rows"]) is int and 0<=e["exact_rows"]<=n,"row count")
    req(isinstance(e["output_sha256"],str) and len(e["output_sha256"])==64 and all(x in "0123456789abcdef" for x in e["output_sha256"]),"digest")
    req((e["exact_rows"]==n)==(e["output_sha256"]==h),"exact digest")
    s=e["status"]
    req(s is None if name=="reference" else len(s)==n and all(type(x) is int and x in (0,1,2) for x in s),"certificate")
    return e["exact_rows"]==n and (s is None or all(z in ((1,2) if name=="strict" and v>512 else (1,)) for z,v in zip(s,vis)))
def timing(orders,times,eligible,blocks):
    req(len(orders)==blocks and all(len(o)==len(eligible) and set(o)==set(eligible) for o in orders),"timing orders")
    req(set(times)==set(w.MODES),"timing modes")
    for name,t in times.items():
        req(len(t)==(blocks if name in eligible else 0) and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in t),"timings")
    return {k:statistics.median(v) if v else None for k,v in times.items()}
def validate(directory):
    j=load(directory/"journal.json");p=directory/"report.json";d=load(p)
    old=load(ROOT/"benchmarks/qsa-indexer-sm120/threshold-joint-probe-v1/journal.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["identity"]==old["identity"],"journal")
    req(j["prior_report_sha256"]==old["report_sha256"]==w.JOINT_SHA and sha(p)==j["report_sha256"] and sha(directory/"worker.log")==j["log_sha256"],"journal evidence")
    req(d["schema"]==1 and d["status"]=="completed" and d["worker_sha256"]==sha(WORKER) and d["probe_sha256"]==w.smoke.PROBE_SHA and d["reference_sha256"]==w.smoke.REF_SHA and d["smoke_worker_sha256"]==w.SMOKE_SHA and d["safe_sha256"]==w.SAFE_SHA and d["joint_report_sha256"]==w.JOINT_SHA,"sources")
    req(d["capability"]==[12,0] and d["device"]==j["identity"]["gpu"],"device")
    frozen=plan.build();req(sha(PLAN)==PLAN_SHA==d["plan_sha256"] and PLAN.read_bytes()==plan.encode(frozen),"plan")
    req(len(d["cases"])==len(frozen["cases"]),"case coverage")
    rows=[];fail=[]
    for i,(c,r) in enumerate(zip(frozen["cases"],d["cases"])):
        req(all(r[k]==v for k,v in c.items()),"case identity")
        n=c["rows"];a,vis=w.fixture(c,frozen["seed"]+i);h=w.smoke.digest_rows([w.smoke.oracle(x,v) for x,v in zip(a,vis)],"i")
        req(r["input_sha256"]==w.smoke.digest_rows(a,"f") and r["visible"]==vis and r["oracle_sha256"]==h,"fixture identity")
        req(set(r["before"])==set(w.MODES),"before modes")
        eligible=[k for k in w.MODES if evidence(r["before"][k],n,h,k,vis)]
        req(set(r["after"])==set(eligible),"after modes")
        after_ok=all(evidence(r["after"][k],n,h,k,vis) for k in eligible)
        mem=r["peak_incremental_allocated_bytes"]
        req(set(mem)==set(eligible) and all(type(x) is int and x>=0 for x in mem.values()),"allocation measurements")
        med=timing(r["timing_orders"],r["timings_us"],eligible,frozen["blocks"])
        g=r["graph_results"];gm=None;graph_ok=True
        if c["graph"] and len(eligible)==len(w.MODES):
            req(g is not None and g["captured"] is True and set(g["outputs"])==set(w.MODES),"graph coverage")
            gm=timing(g["orders"],g["timings_us"],list(w.MODES),frozen["blocks"])
            graph_ok=all(evidence(g["outputs"][k],n,h,k,vis) for k in w.MODES)
        else:req(g is None,"unexpected graph")
        ok=len(eligible)==len(w.MODES) and after_ok and graph_ok
        if not ok:fail.append(c["name"])
        rows.append(dict(**c,exact=ok,median_us=med,peak_incremental_allocated_bytes=mem,graph_median_us=gm,
            threshold_speedup=med["reference"]/med["threshold"] if med["reference"] and med["threshold"] else None,
            strict_speedup=med["reference"]/med["strict"] if med["reference"] and med["strict"] else None,
            strict_over_threshold=med["strict"]/med["threshold"] if med["strict"] and med["threshold"] else None,
            strict_fallback_rows=r["before"]["strict"]["status"].count(2),
            graph_strict_speedup=gm["reference"]/gm["strict"] if gm else None,
            graph_threshold_speedup=gm["reference"]/gm["threshold"] if gm else None))
    return dict(schema=1,identity=j["identity"],cases=len(rows),exact_cases=len(rows)-len(fail),graph_cases=sum(x["graph_median_us"] is not None for x in rows),failed=fail,rows=rows,gate_pass=not fail,
        limitations=["synthetic score values and visibility; observed V4 256 geometries, not real paged scorer",
        "warm repeated call CUDA event envelopes including launch gaps; graph repeated same input (changing-input correctness is separate smoke)",
        "peak incremental PyTorch allocated bytes, not reserved or total device memory",
        "strict timing includes full cutoff construction, certificate, potential recovery and CUDA assertion; no forced fallback timing",
        "numerical/measurement gate, not speedup or production acceptance"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
