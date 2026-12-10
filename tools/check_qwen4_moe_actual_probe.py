"""Independent validation of same-input MoE fixture and isolated candidate evidence."""
import argparse,hashlib,json,math,statistics,sys,re
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
import qwen4_moe_actual_probe_v1 as w
import check_qwen4_component_reprofile as ref
PLAN=ROOT/"benchmarks/performance-sm120/qwen4_reprofile_plan_v2.json"
ARCH=ROOT/"benchmarks/performance-sm120/component-reprofile-v2"
REPROFILE_SHA="1da25a037caddcd5540d1867c378dc7e8554571d7ab685a31200141c3669eabc"
REFERENCE_SHA="b5c872722ea5913e4cedce428840160c67796d332c8a0394bcc9e1c44bdbdd77"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def ishash(x):return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) is not None
def verdict(x):
    req(type(x["exact"]) is bool and ishash(x["actual_sha256"]) and ishash(x["reference_sha256"]),"digest schema")
    req(x["exact"]==(x["actual_sha256"]==x["reference_sha256"]),"exact verdict")
    return x["exact"]
def expected():
    p=ref.frozen_plan();spec={s["name"]:s for s in p["profiles"]}
    return spec,[(name,i,l) for name,steps in w.PICKS.items() for i in steps for l in w.LAYERS]
def validate(directory):
    d=load(directory/"report.json");j=load(directory/"journal.json")
    req(sha(ARCH/"validation.json")==REPROFILE_SHA,"frozen reprofile")
    rp=load(ARCH/"validation.json");req(rp["gate_pass"] and j["identity"]==rp["identity"],"device/previous gate")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["fixture_count"]==27,"journal")
    req(j["reprofile_validation_sha256"]==REPROFILE_SHA and j["reference_performance_sha256"]==REFERENCE_SHA,"prerequisites")
    req(sha(directory/"report.json")==j["report_sha256"] and sha(directory/"worker.log")==j["log_sha256"],"report/log hashes")
    req(d["status"]=="completed" and d["moe_probe_schema"]==1 and d["mode"]=="bi_eager" and "error" not in d,"worker status")
    req(d["moe_probe_worker_sha256"]==sha(w.SELF) and d["fixture_plan_sha256"]==w.SELECTION_SHA==sha(PLAN),"source/plan")
    p=ref.plan.REFS["bi_eager"][0];old=load(p);req(sha(p)==REFERENCE_SHA,"strict Eager reference")
    for k in ("params","actual_config","resolved_scheduler","checkpoint_revision","device","torch","cuda","reference_overlay","dependencies","captures","plan_sha256","probe_sha256","global_bi"):
        req(d[k]==old[k],"reference configuration "+k)
    req(d["metric_sources"]==dict(old["metric_sources"],**w.parent.PINNED,**{k:v for k,v in w.SOURCES.items() if k not in w.parent.PINNED}),"pinned source set")
    req(d["installed_source_unchanged"] is True and d["imports_verified"] is True and not d["samples"] and not d["warmups"] and d["completed_timed"]==0,"sources/diagnostic only")
    spec,want=expected();bench=ref.build_benchmark();profiles={p["name"]:p for p in bench["profiles"]}
    req(d["planned_fixtures"]==27 and len(d["fixture_samples"])==len(w.PICKS),"captured workload")
    for sample,(name,steps) in zip(d["fixture_samples"],w.PICKS.items()):
        req(sample["profile"]==name and sample["selected_steps"]==list(steps),"profile identity")
        s=sample["sample"];ref.audit_sample(s,profiles[name],bench,"bi_eager",True)
        req(s["steps"]==spec[name]["expected_steps"]["bi_eager"] and s["replays"]==[],"actual schedule")
        req([r["ids"] for r in s["requests"]]==spec[name]["expected_ids"]["bi_eager"],"strict output parity")
    req(set(d["loaded_layers"])==set(map(str,w.LAYERS)),"actual layer identities")
    shapes={"w1":[256,1024,2048],"w2":[256,2048,512],"shared_gate_up_proj":[1024,2048],"shared_down_proj":[2048,512],"shared_expert_gate":[1,2048],"router_gate":[256,2048]}
    for l,a in d["loaded_layers"].items():
        req(re.search(r"(?:^|\.)layers\."+l+r"\.",a["prefix"]) and a["expert_class"]=="TritonExperts" and a["router_class"]=="FusedTopKRouter","actual classes")
        req(set(a["weights"])==set(shapes),"weights")
        for k,v in a["weights"].items():
            req(v["shape"]==shapes[k] and v["dtype"]=="torch.bfloat16" and len(v["stride"])==len(shapes[k]) and ishash(v["sha256"]),"loaded weight identity "+k)
    req([(x["profile"],x["step"],x["layer"]) for x in d["fixtures"]]==want,"fixture identities")
    counts={n:Counter() for n in w.TILES};results=[];path_medians=defaultdict(list);parts_medians=defaultdict(list)
    for f in d["fixtures"]:
        name,i,layer=f["profile"],f["step"],f["layer"];rows=spec[name]["expected_steps"]["bi_eager"][i];m=sum(x[-1] for x in rows)
        req(f["rows"]==rows and f["m"]==m and f["config"]==w.REFERENCE,"actual fixture")
        req(len(f["route_ids"])==m and all(type(e) is int for row in f["route_ids"] for e in row),"raw route IDs")
        # Independently derive naive/grouped padded rows from route IDs.
        req(set(f["partitions"])==set(w.partitions(m)) and f["partitions"]==w.partitions(m),"partition coverage")
        inputs={"x":([m,2048],"torch.bfloat16"),"logits":([m,256],"torch.bfloat16"),"route_w":([m,8],"torch.float32"),"route_ids":([m,8],"torch.int32"),"expert_y":([m,2048],"torch.bfloat16"),"shared":([m,2048],"torch.bfloat16"),"shared_gate":([m,1],"torch.bfloat16")}
        req(set(f["inputs"])==set(inputs),"input records")
        for k,(shape,dtype) in inputs.items():
            a=f["inputs"][k]
            # Gate may produce explicit FP32 logits; preserve actual dtype.
            req(a["shape"]==shape and (a["dtype"]==dtype or (k=="logits" and a["dtype"]=="torch.float32") or (k=="route_ids" and a["dtype"]=="torch.int64")) and ishash(a["sha256"]),"tensor "+k)
        checks={"router_logits":"logits","router_weights":"route_w","router_ids":"route_ids","shared":"shared","shared_gate":"shared_gate"}
        for p in ("serial","overlap"):checks.update({p+"_routed":"expert_y",p+"_shared":"shared",p+"_gate":"shared_gate"})
        req(set(f["same_input_checks"])==set(checks),"same-input coverage")
        for k,v in f["same_input_checks"].items():
            req(verdict(v) and v["reference_sha256"]==f["inputs"][checks[k]]["sha256"],"same-input replay "+k)
        req(set(f["tiles"])==set(w.TILES),"tile matrix")
        eligible=[]
        for n,v in f["tiles"].items():
            req(v["config"]==w.tile(n) and set(v["checks"])==set(f["partitions"]),"config/partition identity")
            for part,e in v["checks"].items():
                ids=[f["route_ids"][i] for i in f["partitions"][part]]
                pad=w.padding(ids,v["config"]["BLOCK_SIZE_M"])
                req(e["naive"] is pad["naive"] and e["padded_rows"]==pad["padded_rows"],"actual alignment")
                if part=="full":req(e["reference_sha256"]==f["inputs"]["expert_y"]["sha256"],"actual baseline reference")
                counts[n]["checks"]+=1;counts[n]["exact"]+=verdict(e)
                # All candidate partition reference digests must agree with the reference tile.
                req(e["reference_sha256"]==f["tiles"]["reference"]["checks"][part]["reference_sha256"],"partition reference identity")
            ok=all(e["exact"] for e in v["checks"].values())
            req(v["eligible"] is ok,"eligibility")
            if ok:eligible.append(n);counts[n]["eligible_fixtures"]+=1
        req(f["tiles"]["reference"]["checks"]["full"]["exact"] and f["reference_partition_exact"] is f["tiles"]["reference"]["eligible"],"baseline full replay")
        req(set(f["timing_us"]["routed_tiles"])==set(eligible) and set(f["timing_us"]["paths"])=={"routing","shared","routed","serial","overlap"},"timed arm coverage")
        for group in f["timing_us"].values():
            for a in group.values():req(len(a)==w.BLOCKS and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in a),"warmed latency")
        for k,v in f["timing_us"]["paths"].items():path_medians[k].append(statistics.median(v))
        req(Counter(x["category"] for x in f["parts"]["routed"])==Counter(assignment=1,expert_gemm=2,activation=1,reduce=1),"routed components")
        req(Counter(x["category"] for x in f["parts"]["shared"])==Counter(gate_up_proj=1,down_proj=1,expert_gate=1),"shared projections")
        for group in f["parts"].values():
            for a in group:req(type(a["us"]) in (int,float) and math.isfinite(a["us"]) and a["us"]>=0,"component events")
        meds={k:statistics.median(a) for k,a in f["timing_us"]["routed_tiles"].items()}
        paths={k:statistics.median(a) for k,a in f["timing_us"]["paths"].items()}
        results.append(dict(profile=name,step=i,layer=layer,m=m,active_experts=w.padding(f["route_ids"],64)["active_experts"],
            eligible=eligible,median_routed_us=meds,reference_over_candidate={k:meds["reference"]/v for k,v in meds.items()} if "reference" in meds else {},
            padding={n:v["checks"]["full"]["padded_rows"] for n,v in f["tiles"].items()},median_paths_us=paths,serial_over_overlap=paths["serial"]/paths["overlap"]))
    req([x["phase"] for x in d["telemetry"]]==["before_load","after_load","isolation_start","isolation_end"],"telemetry")
    baseline=counts["reference"]["eligible_fixtures"]==27
    candidates={k:dict(v) for k,v in counts.items()}
    complete=[k for k in w.TILES if k!="reference" and counts[k]["eligible_fixtures"]==27]
    for k in complete:
        xs=[r["reference_over_candidate"][k] for r in results if k in r["reference_over_candidate"]]
        if xs:candidates[k].update(min_speedup=min(xs),median_speedup=statistics.median(xs))
    return dict(schema=1,identity=j["identity"],fixtures=27,actual_profiles=len(w.PICKS),baseline_partition_gate=baseline,
        candidate_summary=candidates,complete_candidates=complete,rows=results,report_sha256=sha(directory/"report.json"),
        gate_pass=baseline,limitations=["actual loaded activations/weights; fixed captured routes for tile measurements",
          "tile exactness compares sampled partitions and actual routed output, not full model acceptance",
          "same-input serial/overlap bypasses modular runner overhead; no end-to-end or Graph timing",
          "event envelopes include launch gaps; repeated warmed single-layer calls may benefit from cache reuse"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
