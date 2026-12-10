"""Independent deterministic CPU oracle reconstruction for isolated GPU smoke."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/"experiments/qsa_threshold_gpu_smoke_v1.py"
s=importlib.util.spec_from_file_location("smoke",WORKER);p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
def req(ok,msg):
    if not ok:raise ValueError(msg)
def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate(directory):
    j=load(directory/"journal.json");r=directory/"report.json";d=load(r)
    baseline=load(ROOT/"benchmarks/performance-sm120/hc-down-graph-performance-v1/journal.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["identity"]==baseline["identity"],"journal")
    req(j["prior_report_sha256"]==baseline["run"]["report_sha256"] and sha(r)==j["report_sha256"] and sha(directory/"worker.log")==j["log_sha256"],"evidence")
    req(d["status"]=="completed" and d["worker_sha256"]==sha(WORKER) and d["probe_sha256"]==p.PROBE_SHA and d["reference_sha256"]==p.REF_SHA,"source")
    req(d["capability"]==[12,0] and d["device"]==j["identity"]["gpu"] and d["seed"]==p.SEED,"device")
    counts={"eager_rows":0,"eager_exact":0,"graph_rows":0,"graph_exact":0,"reference_exact":0,"candidate_reference_exact":0,"certified_rows":0}
    failures=[]
    def check(m,a,desc,kind,label):
        expected=[p.oracle(x,v) for x,(v,_) in zip(a,desc)]
        digest=p.digest_rows(expected,"i");n=len(a)
        req(m["rows"]==n and m["input_sha256"]==p.digest_rows(a,"f") and m["oracle_sha256"]==digest,"reconstructed fixture")
        req(all(isinstance(m[k],str) and len(m[k])==64 and all(x in "0123456789abcdef" for x in m[k]) for k in ("reference_sha256","candidate_sha256")),"output digests")
        for count,h in (("reference_exact","reference_sha256"),("candidate_exact","candidate_sha256")):
            req(type(m[count]) is int and 0<=m[count]<=n and (m[count]==n)==(m[h]==digest),"exact counts")
        req(type(m["candidate_reference_exact"]) is int and 0<=m["candidate_reference_exact"]<=n and (m["candidate_reference_exact"]==n)==(m["candidate_sha256"]==m["reference_sha256"]),"reference parity")
        req(len(m["status"])==n and all(type(x) is int and x in (0,1) for x in m["status"]),"certificates")
        req(m["failed_rows"]==sorted(set(m["failed_rows"])) and all(0<=i<n for i in m["failed_rows"]),"failure rows")
        ok=all(x==1 for x in m["status"]) and m["candidate_exact"]==m["reference_exact"]==m["candidate_reference_exact"]==n
        req(ok==(not m["failed_rows"]),"failure accounting")
        counts[kind+"_rows"]+=n;counts[kind+"_exact"]+=m["candidate_exact"]
        counts["reference_exact"]+=m["reference_exact"];counts["candidate_reference_exact"]+=m["candidate_reference_exact"]
        counts["certified_rows"]+=sum(m["status"])
        if not ok:failures.append([kind,label,m["failed_rows"]])
    req([x["width"] for x in d["eager"]]==list(p.WIDTHS),"Eager coverage")
    for (w,desc,a),m in zip(p.cases(),d["eager"]):check(m,a,desc,"eager",w)
    req([(x["width"],x["rows"]) for x in d["graphs"]]==[(w,m) for w in p.GRAPH_WIDTHS for m in p.GRAPH_ROWS],"Graph coverage")
    for g in d["graphs"]:
        w,m=g["width"],g["rows"];req(g["captured"] is True and g["stable_output"] is True and [x["replay"] for x in g["replays"]]==list(range(p.REPLAYS)),"real replay metadata")
        for r,x in enumerate(g["replays"]):
            desc,a=p.graph_case(w,m,r);check(x,a,desc,"graph",[w,m,r])
    bad=d["malformed"];req(bad["names"]==[x[0] for x in p.malformed()[0]],"malformed fixtures")
    req(len(bad["status"])==len(bad["all_minus_one"])==8 and all(type(x) is int and x in (0,1) for x in bad["status"]) and all(type(x) is bool for x in bad["all_minus_one"]),"malformed output schema")
    malformed_exact=sum(s==0 and t for s,t in zip(bad["status"],bad["all_minus_one"]))
    req(counts["eager_rows"]==518 and counts["graph_rows"]==90,"complete row count")
    return dict(schema=1,identity=j["identity"],**counts,malformed_exact=malformed_exact,malformed_rows=8,
        failures=failures,gate_pass=not failures and malformed_exact==8,
        limitations=["synthetic rows only, not real paged scores or fused prepare","not timed; no performance or serving acceptance","all -1 rejected output is diagnostic only"])
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("directory",type=Path);ap.add_argument("--output",type=Path);a=ap.parse_args()
    d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
