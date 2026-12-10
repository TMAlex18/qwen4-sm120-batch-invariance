"""Independent schema/identity and exact-reference gate for HC tile diagnostics."""
import argparse,hashlib,importlib.util,json,math,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/"experiments/qwen4_hc_tile_probe_v1.py"
sp=importlib.util.spec_from_file_location("hc_plan",WORKER);plan=importlib.util.module_from_spec(sp);sp.loader.exec_module(plan)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def require(ok,msg):
    if not ok:raise ValueError(msg)
def is_hash(x):return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)
def validate(directory):
    j=read(directory/"journal.json");p=directory/"report.json";log=directory/"worker.log"
    ref=read(ROOT/"benchmarks/performance-sm120/g4-r2-20261210/supervisor.json")
    require(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["identity"]==ref["identity"],"journal")
    require(sha(p)==j["report_sha256"] and sha(log)==j["log_sha256"],"journal hashes")
    d=read(p)
    require(d["schema"]==1 and d["status"]=="completed" and d["installed_source_unchanged"] is True,"completion/source")
    require(d["worker_sha256"]==sha(WORKER) and d["sources"]==plan.SOURCES and d["checkpoint_revision"]==plan.REVISION and d["model_lock_sha256"]==plan.LOCK_SHA,"source identity")
    require(d["capability"]==[12,0] and d["device"]==j["identity"]["gpu"],"hardware identity")
    require(d["rows"]==list(plan.ROWS) and d["configs"]==plan.CONFIGS and d["seed"]==plan.SEED and d["blocks"]==plan.BLOCKS and d["inner"]==plan.INNER,"plan identity")
    require([(x["name"],x["n"],x["k"]) for x in d["fixtures"]]==plan.expected_fixtures(),"fixture coverage")
    groups={};reference_fail=[];comparisons=0
    modules={n:(prefix,combined) for n,prefix,combined in plan.MODULES}
    for f in d["fixtures"]:
        module,kind=f["name"].rsplit("_",1);prefix,combined=modules[module]
        keys=[prefix+".input_mix_weight_"+kind+".weight"]
        if combined and kind=="down":keys.append(prefix+".block_inject_weight.weight")
        require([x["key"] for x in f["weights"]]==keys and all(is_hash(x["sha256"]) for x in f["weights"]),"weight identities")
        require(is_hash(f["weight_sha256"]) and is_hash(f["input_bank_sha256"]),"fixture digests")
        require([x["m"] for x in f["results"]]==list(plan.ROWS),"row coverage")
        for row in f["results"]:
            m=row["m"];pair=f["name"]+"/"+str(m)
            require(row["reference_config"]==plan.CONFIGS["reference"],"actual BI config")
            refs=row["reference_layouts"];require([x["layout"] for x in refs]==["prefix","changed_companions"],"layout coverage")
            require(all(is_hash(x["sha256"]) and type(x["singleton_diff"]) is int and 0<=x["singleton_diff"]<=min(m,2)*f["n"] for x in refs),"reference evidence")
            ref_ok=all(x["singleton_diff"]==0 for x in refs)
            require(row["reference_invariant"] is ref_ok,"reference verdict")
            if not ref_ok:reference_fail.append(pair)
            require(set(row["candidates"])==set(plan.CONFIGS),"config coverage")
            eligible=[];base=row["candidates"]["reference"]["timings_us"]
            for name,c in row["candidates"].items():
                rows=c["layouts"];require([x["layout"] for x in rows]==[x["layout"] for x in refs],"candidate layout order")
                for x,r in zip(rows,refs):
                    require(is_hash(x["sha256"]) and type(x["finite"]) is bool,"candidate evidence")
                    require(type(x["different_elements"]) is int and 0<=x["different_elements"]<=m*f["n"] and type(x["singleton_diff"]) is int and 0<=x["singleton_diff"]<=min(m,2)*f["n"],"comparison counts")
                    require((x["sha256"]==r["sha256"])==(x["different_elements"]==0),"digest comparison")
                    if name=="reference":require(x["different_elements"]==0 and x["finite"] and x["singleton_diff"]==r["singleton_diff"],"reference direct kernel drift")
                    comparisons+=1
                exact=ref_ok and all(x["finite"] and x["different_elements"]==x["singleton_diff"]==0 for x in rows)
                times=c["timings_us"];require(len(times)==(plan.BLOCKS if exact else 0),"timing eligibility")
                require(all(type(t) in (float,int) and math.isfinite(t) and t>0 for t in times),"time values")
                if exact:eligible.append(name)
                key=(f["n"],f["k"],m,name);groups.setdefault(key,[]).append(dict(fixture=f["name"],exact=exact,
                    us=statistics.median(times) if times else None,
                    speedup=statistics.median(base)/statistics.median(times) if times and base else None))
            orders=row["timing_orders"];require(len(orders)==plan.BLOCKS and all(len(x)==len(eligible) and set(x)==set(eligible) for x in orders),"timing order coverage")
    require(comparisons==len(plan.expected_fixtures())*len(plan.ROWS)*len(plan.CONFIGS)*2,"comparison coverage")
    rows=[]
    for (n,k,m,name),obs in sorted(groups.items()):
        ok=all(x["exact"] for x in obs)
        rows.append(dict(n=n,k=k,m=m,config=name,exact_all_fixtures=ok,observations=obs,
                         minimum_speedup=min(x["speedup"] for x in obs) if ok else None))
    return dict(schema=1,identity=j["identity"],comparison_count=comparisons,reference_failures=reference_fail,
        reference_gate=not reference_fail,rows=rows,
        limitations=["synthetic activations and real selected checkpoint weights, not full model hidden states",
            "merged fixture uses explicit zero padding; installed weight loader pad bytes not asserted",
            "direct persistent kernel event envelopes including launch/allocations, warm repeated inputs; not end-to-end throughput",
            "candidate M/N tiles preserve fixed K=64 but exactness is empirical; no runtime change or production acceptance",
            "no CUDA Graph or full-model parity gate yet"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:r=validate(a.directory)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID: "+str(e)+"\n")
    raw=(json.dumps(r,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if r["reference_gate"] else 2)
