"""Independent exact recovery and strict-error report validation."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
import qsa_threshold_safe_probe_v1 as w
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def validate(directory):
    p=directory/"report.json";d=load(p);j=load(directory/"journal.json")
    old=load(ROOT/"benchmarks/qsa-indexer-sm120/threshold-paged-probe-v1/journal.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["identity"]==old["identity"],"journal")
    req(j["prior_report_sha256"]==old["report_sha256"]==w.PAGED_SHA and sha(p)==j["report_sha256"] and sha(directory/"worker.log")==j["log_sha256"],"hashes")
    req(d["schema"]==1 and d["status"]=="completed" and d["worker_sha256"]==sha(Path(w.__file__)) and d["safe_sha256"]==w.SAFE_SHA and d["smoke_worker_sha256"]==w.SMOKE_SHA and d["prior_paged_sha256"]==w.PAGED_SHA,"source")
    req(d["device"]==j["identity"]["gpu"] and d["capability"]==[12,0],"GPU")
    counts=dict(normal_rows=0,normal_exact=0,normal_fallbacks=0,forced_rows=0,forced_exact=0,forced_fallbacks=0,graph_rows=0,graph_exact=0,graph_fallbacks=0)
    failures=[]
    def check(m,vals,ds,kind,forced,label):
        n=len(vals);target=[w.old.oracle(x,k) for x,(k,_) in zip(vals,ds)];h=w.old.digest_rows(target,"i")
        req(m["rows"]==n and m["input_sha256"]==w.old.digest_rows(vals,"f") and m["oracle_sha256"]==h,"fixture")
        req(type(m["exact_rows"]) is int and 0<=m["exact_rows"]<=n and (m["exact_rows"]==n)==(m["output_sha256"]==h),"output")
        st=m["status"];ex=[2 if forced and k>512 else 1 for k,_ in ds]
        req(m["expected_status"]==ex and len(st)==n and all(type(s) is int and s in (0,1,2) for s in st),"status schema")
        ok=all(s==t if forced else s in (1,2) and (k>512 or s==1) for s,t,(k,_) in zip(st,ex,ds))
        req(m["exact_status"] is ok,"status verdict")
        counts[kind+"_rows"]+=n;counts[kind+"_exact"]+=m["exact_rows"];counts[kind+"_fallbacks"]+=st.count(2)
        if not ok or m["exact_rows"]!=n:failures.append(label)
    req([x["width"] for x in d["eager"]]==list(w.old.WIDTHS),"Eager coverage")
    for (width,ds,vals),m in zip(w.old.cases(),d["eager"]):
        check(m["normal"],vals,ds,"normal",False,[width,"normal"])
        check(m["forced"],vals,ds,"forced",True,[width,"forced"])
    req([(x["width"],x["rows"]) for x in d["graphs"]]==[(width,m) for width in w.old.GRAPH_WIDTHS for m in w.old.GRAPH_ROWS],"Graph coverage")
    for g in d["graphs"]:
        req(g["captured"] is True and g["stable_output"] is True and [x["replay"] for x in g["replays"]]==list(range(w.old.REPLAYS)),"graph replay")
        for i,m in enumerate(g["replays"]):
            ds,vals=w.old.graph_case(g["width"],g["rows"],i);check(m,vals,ds,"graph",True,[g["width"],g["rows"],i])
    ds,vals,_=w.old.malformed();bad=d["invalid"];h=w.old.digest_rows([w.old.oracle(x,ds[i][1]) for i,x in enumerate(vals[:4])]+[[-1]*512]*4,"i")
    req(bad["names"]==[x[0] for x in ds] and bad["expected_sha256"]==h,"malformed identities")
    invalid_ok=bad["status"]==[2]*4+[0]*4 and bad["output_sha256"]==h and bad["exact_rows"]==8
    children=d["negative_children"];req([x["mode"] for x in children]==["eager","graph"],"negative coverage")
    neg_ok=[]
    for x in children:
        mode=x["mode"];ok=x["returncode"]==23 and x["expected_error_marker"] is True and "NEGATIVE_BEGIN "+mode in x["stdout"] and "NEGATIVE_EXPECTED_DEVICE_ASSERT "+mode in x["stdout"] and (mode!="graph" or "NEGATIVE_CAPTURE_READY" in x["stdout"])
        neg_ok.append(ok)
    req(counts["normal_rows"]==counts["forced_rows"]==518 and counts["graph_rows"]==90,"complete counts")
    return dict(schema=1,identity=j["identity"],**counts,invalid_cases_exact=invalid_ok,strict_negative_children_pass=sum(neg_ok),failures=failures,
        gate_pass=not failures and invalid_ok and all(neg_ok),
        limitations=["synthetic score fixtures; not actual fused prepare or serving integration","rare fallback uses integer rank search; no timing claim for strict wrapper","invalid valid scores/geometry abort CUDA context; not a recoverable production request error"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args();d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
