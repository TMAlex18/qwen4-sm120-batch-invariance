"""Verify all MoE gate row geometries and actual paired changing-input Graph evidence."""
import argparse,hashlib,json,sys,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PRIOR=ROOT/"benchmarks/performance-sm120/moe-projection-probe-v1"
WORKER=ROOT/"experiments/qwen4_moe_gate_exhaustive_v1.py"
sys.path.insert(0,str(ROOT/"experiments"))
import qwen4_moe_gate_exhaustive_v1 as plan
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def ishash(x):return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)
def compare(row,size):
    req(all(ishash(row[k]) for k in ("input_sha256","reference_sha256","candidate_sha256")),"hashes")
    count=row["different_elements"];req(type(count) is int and 0<=count<=size,"difference count")
    req((row["reference_sha256"]==row["candidate_sha256"])==(count==0) and type(row["finite"]) is bool,"digest verdict")
    return count==0 and row["finite"]
def validate(directory):
    p=directory/"report.json";j=load(directory/"journal.json");log=directory/"worker.log";d=load(p)
    baseline=load(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")
    req(j["status"]=="completed" and j["returncode"]==0 and j["identity"]==baseline["identity"],"journal")
    req(sha(p)==j["report_sha256"] and sha(log)==j["log_sha256"],"journal hashes")
    req(sha(PRIOR/"report.json")==plan.PRIOR_REPORT_SHA==d["prior_report_sha256"]==j["prior_report_sha256"],"prior evidence")
    old=load(PRIOR/"report.json")
    req(d["status"]=="completed" and d["schema"]==1 and d["installed_source_unchanged"] is True,"completion")
    req(d["worker_sha256"]==sha(WORKER) and d["prior_moe_report_sha256"]==plan.PRIOR_MOE_SHA,"source identity")
    req(sha(PRIOR/"validation.json")==plan.PRIOR_VALIDATION_SHA,"prior validation")
    req(d["sources"]==plan.SOURCES and d["checkpoint_revision"]==plan.REVISION and d["model_lock_sha256"]==plan.LOCK_SHA,"locked sources")
    req(d["capability"]==[12,0] and d["device"]==j["identity"]["gpu"] and d["reference_config"]==plan.REFERENCE and d["candidate_config"]==plan.CANDIDATE and d["seed"]==plan.SEED,"geometry/config")
    fixtures=[(l,k,*plan.SHAPES[k],old["loaded_layers"][str(l)]["weights"][k]["sha256"]) for l in plan.LAYERS for k in plan.KINDS]
    req([(f["layer"],f["kind"],f["n"],f["k"],f["weight_sha256"]) for f in d["fixtures"]]==fixtures,"actual loaded weight hashes")
    eager=graph=exact_eager=exact_graph=0;fails=[];timings=[]
    for f,o in zip(d["fixtures"],fixtures):
        name=str(f["layer"])+"/"+f["kind"];n=f["n"]
        req(f["key"]==plan.weight_key(f["layer"],f["kind"]) and ishash(f["input_bank_sha256"]),"checkpoint key/independent inputs")
        req([(r["m"],r["layout"]) for r in f["eager"]]==[(m,l) for m in plan.ROWS for l in ("prefix","changed_companions")],"eager coverage")
        for r in f["eager"]:
            m=r["m"];ok=compare(r,m*n)
            for k in ("reference_anchor_diff","candidate_anchor_diff"):req(type(r[k]) is int and 0<=r[k]<=min(m,2)*n,"anchor evidence")
            ok=ok and r["reference_anchor_diff"]==r["candidate_anchor_diff"]==0
            eager+=1;exact_eager+=ok
            if not ok:fails.append([name,"eager",m,r["layout"]])
        req([g["width"] for g in f["graphs"]]==list(plan.WIDTHS),"graph widths")
        for g in f["graphs"]:
            m=g["width"];rs=g["replays"]
            req(g["captured"] is True and g["stable_outputs"] is True and [r["replay"] for r in rs]==list(range(plan.REPLAYS)),"capture/replay")
            req(len({r["input_sha256"] for r in rs})==plan.REPLAYS,"distinct inputs")
            all_ok=True
            for r in rs:
                ok=compare(r,m*n)
                count=r["reference_graph_diff"]
                req(type(count) is int and 0<=count<=m*n and ishash(r["reference_graph_sha256"]),"reference graph")
                req((count==0)==(r["reference_sha256"]==r["reference_graph_sha256"]),"reference graph verdict")
                ok=ok and count==0;all_ok=all_ok and ok
                graph+=1;exact_graph+=ok
                if not ok:fails.append([name,"graph",m,r["replay"]])
            ts=g["timing_us"]
            req(set(ts)==({"reference","candidate"} if all_ok else set()),"eligible graph timing")
            if all_ok:
                for v in ts.values():req(len(v)==plan.BLOCKS and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in v),"graph timing blocks")
                a,b=map(statistics.median,(ts["reference"],ts["candidate"]))
                timings.append(dict(layer=f["layer"],kind=f["kind"],width=m,reference_us=a,candidate_us=b,speedup=a/b))
    req(eager==3096 and graph==120,"complete comparisons")
    return dict(schema=1,identity=j["identity"],eager_comparisons=eager,eager_exact=exact_eager,graph_comparisons=graph,graph_exact=exact_graph,
        failures=fails,gate_pass=not fails,graph_timings=timings,limitations=["six selected real checkpoint weights hash-matched to prior actual loaded weights; scaled synthetic activations, not full model outputs",
            "integer M=1..258 sampled with two layouts; not proof for all input values",
            "paired direct captured GEMM timing, not whole-engine Graph integration"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:d=validate(a.directory)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID: "+str(e)+"\n")
    raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
