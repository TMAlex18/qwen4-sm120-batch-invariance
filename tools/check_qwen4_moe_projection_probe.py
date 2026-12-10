"""Validate recaptured actual projection inputs, pinned configs, and exact candidate outputs."""
import argparse,ast,hashlib,json,math,statistics,sys
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
import qwen4_moe_projection_probe_v1 as w
import check_qwen4_moe_actual_probe as prev
import check_qwen4_component_reprofile as ref
PRIOR=ROOT/"benchmarks/performance-sm120/moe-actual-probe-v1"
PRIOR_VAL_SHA="a3fbae45ebb1f9c7dce5015ef5e8a730e432a272dcecc63581b97c8a6be1290f"
CONFIG_SHA="c76c3f24aaab067a72b869c73e5c767c08418e162508290a41ee79217abc4bb3"
sha,load,req,verdict,ishash=prev.sha,prev.load,prev.req,prev.verdict,prev.ishash
DEFAULT=dict(BLOCK_SIZE_M=128,BLOCK_SIZE_N=128,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,num_warps=8,num_stages=3)
def configs():
    p=next((ROOT/"vendor-reference").rglob("batch_invariant_configs.py"));req(sha(p)==CONFIG_SHA,"config source")
    tree=ast.parse(p.read_text(encoding="utf8"))
    d=next(n.value for n in tree.body if isinstance(n,ast.AnnAssign) and getattr(n.target,"id","")=="_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS")
    sm=next(v for k,v in zip(d.keys,d.values) if ast.literal_eval(k)=="sm120")
    out={}
    for k,v in zip(sm.keys,sm.values):
        shape=ast.literal_eval(k)
        if shape not in w.PROJ_SHAPES.values():continue
        kw={x.arg:x.value for x in v.keywords};bk=ast.literal_eval(kw["block_k"])
        buckets=[]
        for r in kw["m_buckets"].elts:
            m=ast.literal_eval(r.elts[0]);bm,bn,warps,stages=[ast.literal_eval(x) for x in r.elts[1].args]
            buckets.append((m,dict(BLOCK_SIZE_M=bm,BLOCK_SIZE_N=bn,BLOCK_SIZE_K=bk,GROUP_SIZE_M=8,num_warps=warps,num_stages=stages)))
        out[shape]=buckets
    req(set(out)=={(1024,2048),(2048,512)},"shape table identity")
    return out
def resolve(table,shape,m):
    xs=table.get(shape)
    return dict(DEFAULT) if xs is None else next((c for limit,c in xs if m<=limit),xs[-1][1])
def validate(directory):
    j=load(directory/"journal.json");d=load(directory/"report.json");old=load(PRIOR/"report.json");table=configs()
    req(sha(PRIOR/"report.json")==w.MOE_REPORT_SHA and sha(PRIOR/"validation.json")==PRIOR_VAL_SHA,"prior evidence")
    req(j["identity"]==load(PRIOR/"journal.json")["identity"] and j["status"]=="completed" and j["schema"]==1 and j["returncode"]==0 and j["fixture_count"]==27,"journal")
    req(j["prior_moe_report_sha256"]==w.MOE_REPORT_SHA and j["prior_moe_validation_sha256"]==PRIOR_VAL_SHA,"prerequisites")
    req(sha(directory/"report.json")==j["report_sha256"] and sha(directory/"worker.log")==j["log_sha256"],"report/log bytes")
    req(d["status"]=="completed" and d["projection_probe_schema"]==1 and d["projection_probe_worker_sha256"]==sha(w.SELF) and d["prior_moe_report_sha256"]==w.MOE_REPORT_SHA,"worker")
    req(d["installed_source_unchanged"] and d["imports_verified"] and not d["samples"] and not d["warmups"] and d["completed_timed"]==0,"diagnostic integrity")
    for k in ("mode","params","actual_config","resolved_scheduler","checkpoint_revision","device","torch","cuda","reference_overlay","dependencies","captures","plan_sha256","probe_sha256","global_bi","fixture_plan_sha256","loaded_layers","planned_fixtures"):
        req(d[k]==old[k],"reference identity "+k)
    req(d["metric_sources"]==dict(old["metric_sources"],**{"vllm/model_executor/determinism/batch_invariant.py":"94d52b1461bfb8982cc9fa7f1b7fb33b5b97cba4d033c52d534a138af79fa85c"}),"source pins")
    specs,expected=prev.expected();bench=ref.build_benchmark();profiles={x["name"]:x for x in bench["profiles"]}
    req(len(d["fixture_samples"])==len(w.old.PICKS),"capture workload count")
    for a,(p,steps) in zip(d["fixture_samples"],w.old.PICKS.items()):
        s=a["sample"];req(a["profile"]==p and a["selected_steps"]==list(steps),"profile")
        ref.audit_sample(s,profiles[p],bench,"bi_eager",True)
        req(s["steps"]==specs[p]["expected_steps"]["bi_eager"] and not s["replays"] and [r["ids"] for r in s["requests"]]==specs[p]["expected_ids"]["bi_eager"],"frozen schedule/output")
    req([(x["profile"],x["step"],x["layer"]) for x in d["fixtures"]]==expected,"fixture order")
    summary={p:{n:Counter() for n in w.PROJ_TILES} for p in w.PROJ_SHAPES};rows=[]
    for f,b in zip(d["fixtures"],old["fixtures"]):
        for k in ("profile","step","layer","rows","m","inputs","partitions"):
            req(f[k]==b[k],"recaptured exact fixture "+k)
        m=f["m"];req(set(f["projections"])==set(w.PROJ_SHAPES),"projection identities")
        for name,p in f["projections"].items():
            n,k=w.PROJ_SHAPES[name];cfg=resolve(table,(n,k),m)
            req(p["actual_config"]==cfg and p["default_config"]==DEFAULT,"actual resolved config")
            req(p["weight_sha256"]==old["loaded_layers"][str(f["layer"])]["weights"][name]["sha256"],"weight bytes")
            for t,shape in (("input",[m,k]),("output",[m,n])):
                req(p[t]["shape"]==shape and p[t]["dtype"]=="torch.bfloat16" and ishash(p[t]["sha256"]),"tensor provenance")
            if name!="shared_down_proj":req(p["input"]==f["inputs"]["x"],"shared/router input")
            match={"router_gate":"logits","shared_down_proj":"shared","shared_expert_gate":"shared_gate"}.get(name)
            if match:req(p["output"]==f["inputs"][match],"actual projection output")
            req(set(p["candidates"])==set(w.PROJ_TILES),"candidate coverage")
            eligible=[]
            for a,v in p["candidates"].items():
                req(set(v["checks"])==set(f["partitions"]),"partitions")
                for part,e in v["checks"].items():
                    rc=resolve(table,(n,k),len(f["partitions"][part]))
                    req(e["config"]==w.projection_config(a,rc) and rc["BLOCK_SIZE_K"]==cfg["BLOCK_SIZE_K"],"fixed K/config")
                    ok=verdict(e);summary[name][a]["checks"]+=1;summary[name][a]["exact"]+=ok
                    req(e["reference_sha256"]==p["candidates"]["reference"]["checks"][part]["reference_sha256"],"same partition target")
                    if part=="full":req(e["reference_sha256"]==p["output"]["sha256"],"actual capture output hash")
                ok=all(x["exact"] for x in v["checks"].values())
                req(v["eligible"] is ok,"eligibility")
                if ok:eligible.append(a);summary[name][a]["eligible_fixtures"]+=1
            req(p["candidates"]["reference"]["checks"]["full"]["exact"],"actual reference replay")
            req(set(p["timing_us"])==set(eligible),"timing only eligible")
            for a,xs in p["timing_us"].items():
                req(len(xs)==w.old.BLOCKS and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in xs),"timing values")
            med={a:statistics.median(xs) for a,xs in p["timing_us"].items()}
            ratios={a:med["reference"]/x for a,x in med.items()} if "reference" in med else {}
            rows.append(dict(profile=f["profile"],step=f["step"],layer=f["layer"],m=m,projection=name,actual_config=cfg,
                             eligible=eligible,median_us=med,reference_over_candidate=ratios))
    req(len(rows)==108,"projection fixtures")
    req([x["phase"] for x in d["telemetry"]]==["before_load","after_load","isolation_start","isolation_end"],"telemetry")
    summary={p:{n:dict(a) for n,a in xs.items()} for p,xs in summary.items()}
    for p,xs in summary.items():
        for n,a in xs.items():
            if a.get("eligible_fixtures")==27:
                v=[r["reference_over_candidate"][n] for r in rows if r["projection"]==p and n in r["reference_over_candidate"]]
                if len(v)==27:a.update(min_speedup=min(v),median_speedup=statistics.median(v),faster=sum(x>1 for x in v))
    gate=all(xs["reference"].get("eligible_fixtures")==27 for xs in summary.values())
    return dict(schema=1,identity=j["identity"],fixtures=27,projection_fixtures=108,summary=summary,rows=rows,gate_pass=gate,
        report_sha256=sha(directory/"report.json"),limitations=["same real captured input and actual loaded weights; direct same-kernel launch envelope, including allocation and host gaps",
        "no complete shared/MoE path or full-model candidate timing; no Graph replay or exhaustive row coverage",
        "repeated same-projection timing may favor cache residency"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
