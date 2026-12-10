"""Independently validate the actual HC down path against accepted Eager 258."""
import argparse,hashlib,json,re,sys,tempfile
from pathlib import Path
import check_qwen4_budget258_regression as budget
import build_qwen4_bi_hc_down_candidate as builder
ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/"benchmarks/performance-sm120"
REF=ARCHIVE/"budget258-regression-v1"
ISOLATED=ARCHIVE/"hc-down-exhaustive-v1"
WORKER=ROOT/"experiments/qwen4_hc_down_regression_v1.py"
REF_REPORT_SHA="325ddfe455482d4c8c02452c045fe7e69d65117d3f0e76038ac23c808b46e1bd"
REF_RECORDS_SHA="897533f8eae244d565f51ae77477529c4f0e75dc3fe90f16a1756348d8579e1f"
ISO_SHA="2bf79ec0a71b33e84392a5ae1ecf043f3cec063853cee5aebb2f87c939273ce4"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def ishash(x):return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)
def expected_params(ref):
    return dict(ref,additional_config=dict(ref["additional_config"],qwen4_sm120_bi_hc_down=True))
def modules_check(modules,isolated):
    req(len(modules)==81,"HC module count")
    names={}
    for prefix,m in modules.items():
        match=re.search(r"(?:^|\.)layers\.(\d+)\.(attn|mlp)_hyper_connection\.input_mix_weight_down_block_inject$",prefix)
        if match:key=(int(match[1]),match[2]);n=272
        elif prefix.endswith("hyper_connection_mixer.input_mix_weight_down"):key=("final",);n=256
        else:raise ValueError("unrecognized HC module "+prefix)
        req(key not in names,"duplicate HC module")
        req(m["shape"]==[n,8192] and m["dtype"]=="torch.bfloat16" and m["contiguous"] is True and m["padding_nonzero"]==0 and ishash(m["weight_sha256"]),"loaded HC weight")
        names[key]=m["weight_sha256"]
    expected={(i,kind) for i in range(40) for kind in ("attn","mlp")}|{("final",)}
    req(set(names)==expected,"complete HC module identities")
    fixtures={f["name"]:f["weight_sha256"] for f in isolated["fixtures"]}
    req(names[(0,"attn")]==fixtures["attn0_down"] and names[(37,"mlp")]==fixtures["mlp37_down"] and names[("final",)]==fixtures["final_down"],"actual loaded versus isolated weight parity")
    return len(names)
def route_counts(records):
    total_steps=total_tokens=0
    for r in records:
        steps=len(r["steps"]);tokens=sum(x[-1] for step in r["steps"] for x in step)
        t=r["trace"]
        req(t["hc_down_calls"]==81*steps and t["hc_down_merged"]==80*steps and t["hc_down_final"]==steps and t["hc_down_rows"]==81*tokens,"HC route count")
        total_steps+=steps;total_tokens+=tokens
    return dict(steps=total_steps,scheduled_tokens=total_tokens,hc_calls=81*total_steps,hc_merged_calls=80*total_steps,hc_final_calls=total_steps,hc_rows=81*total_tokens)
def base_checker(manifest):
    req(sha(budget.PARENT)==budget.PARENT_SHA,"original validator hash")
    source=budget.PARENT.read_text(encoding="utf8")
    for a,b in (
        ("0<n<=256","0<n<=258"),
        ("total<=256","total<=258"),
        ("    old=load(v4s)",'''    old=load(v4s)
    old["params"]=EXPECTED_PARAMS(dict(old["params"],max_num_batched_tokens=258))
    old["actual_config"]=dict(old["actual_config"],max_num_batched_tokens=258)
    old["overlay"]=HC_MANIFEST["files"]
    old["dependencies"]=HC_MANIFEST["dependencies"]'''),
        ("manifest=builder.build(Path(tmp)/\"overlay\")","manifest=HC_MANIFEST"),
    ):
        req(source.count(a)==1,"validator anchor")
        source=source.replace(a,b)
    ns=dict(__name__="hc_down_base_checker",__file__=str(budget.PARENT),HC_MANIFEST=manifest,EXPECTED_PARAMS=expected_params)
    exec(compile(source,str(budget.PARENT),"exec"),ns)
    return ns["validate"]
def validate(directory):
    p=directory/"report.json";records=directory/"report_records.jsonl";log=directory/"worker.log"
    j=load(directory/"journal.json");d=load(p);ref=load(REF/"report.json");iso=load(ISOLATED/"report.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["completed_calls"]==583,"journal")
    ref_j=load(REF/"journal.json")
    req(j["identity"]==ref_j["identity"] and j["reference_report_sha256"]==REF_REPORT_SHA and j["isolation_report_sha256"]==ISO_SHA,"device/prerequisites")
    req(sha(REF/"report.json")==REF_REPORT_SHA and sha(REF/"report_records.jsonl")==REF_RECORDS_SHA and sha(ISOLATED/"report.json")==ISO_SHA,"reference digests")
    req(sha(p)==j["report_sha256"] and sha(records)==j["records_sha256"] and sha(log)==j["log_sha256"],"evidence hashes")
    req(d["hc_down_worker_sha256"]==sha(WORKER) and d["budget_candidate"]==258,"worker")
    req(d["params"]==expected_params(ref["params"]) and d["actual_config"]==ref["actual_config"] and d["resolved_scheduler"]==ref["resolved_scheduler"],"configuration delta")
    with tempfile.TemporaryDirectory() as t:manifest=builder.build(Path(t)/"overlay")
    req(d["overlay"]==manifest["files"] and d["dependencies"]==manifest["dependencies"],"manifest")
    result=base_checker(manifest)(p,records)
    actual=budget.v4.rows(records);previous=budget.v4.rows(REF/"report_records.jsonl")
    req(all(a["steps"]==b["steps"] for a,b in zip(actual,previous)),"scheduler trace drift")
    cross=budget.compare_v4(actual,previous)
    counts=route_counts(actual)
    module_count=modules_check(d["hc_down_modules"],iso)
    return dict(schema=1,identity=j["identity"],budget=258,manifest=manifest,
        prior_budget258_comparison=cross,original_v4_gate=result,actual_hc_module_count=module_count,actual_hc_routes=counts,
        report_sha256=sha(p),records_sha256=sha(records),
        gate_pass=result["gate_pass"] and cross["output_exact"]==1162,
        limitations=["Eager 258 only; no change to V5 Graph","returned Top-20 and exact sampled schedule, not full-vocabulary equivalence or task accuracy"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:d=validate(a.directory)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID: "+str(e)+"\n")
    raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
