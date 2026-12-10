"""Independent verification of the pinned GDN gated RMSNorm tiling probe."""
import argparse
import hashlib
import json
import math
from pathlib import Path

REPORT_SHA="775ccf7e105a9753e8133e79228d6d503c329c8d0124d493187a573582d82f24"
PROBE_SHA="12f0298ac6b0220921ad829a352509179d9f31294eb1ed26a5d54ccf9f0099e1"
SOURCES={
    "vllm.third_party.flash_linear_attention.ops.layernorm_guard":"64ffce7f1f394b6fedabbca74d5dbca7b7b20c6af5d7a3988120764d5234d0de",
    "vllm.model_executor.layers.layernorm":"4665111402aa69bb0cf1152ab6b4c2225d985c62a3f72316c0fc4d67e2ad7154",
}
WEIGHTS={
    "12":{"dtype":"torch.bfloat16","sha256":"b2ece03f1e2e13e6d97bccbb2e69c250c8f6f7de1c5ae1c68316a20daf0ca78a"},
    "37":{"dtype":"torch.bfloat16","sha256":"cd9837022652c0c1b1d5309c9a2f4b0f9f446427a7c4b49bd6cc7e41d40951d9"},
}
def require(ok,msg):
    if not ok:raise ValueError(msg)

def check_metric(m):
    require(set(m)=={"exact","different_elements","total_elements","max_abs","different_tokens","finite"},"metric fields")
    require(type(m["exact"]) is bool and m["finite"] is True,"metric flags")
    require(m["total_elements"]==1048576,"tensor coverage")
    n=m["different_elements"];t=m["different_tokens"];a=m["max_abs"]
    require(type(n) is int and 0<=n<=1048576 and type(t) is int and 0<=t<=min(256,n),"difference counts")
    require(n<=t*4096 and math.isfinite(a) and a>=0,"metric range")
    require(m["exact"]==(n==0)==(t==0)==(a==0.0),"metric inconsistency")
    return m["exact"]

def validate(d):
    require("error" not in d and d["probe_sha256"]==PROBE_SHA and d["sources"]==SOURCES,"source/probe mismatch")
    require(d["capability"]==[12,0] and "RTX PRO 6000" in d["device"] and d["sm_count"]==188,"device")
    require(d["weights"]==WEIGHTS and d["fixture"]==dict(seed=20261210,heads=32,dim=128,tokens=256,eps=1e-6,activation="sigmoid"),"fixture")
    counts=(1,2,8,17,33,65,129,256)
    expected=[(l,n,m) for l in (12,37) for n in counts for m in ("packed","contiguous")]
    require([(r["layer"],r["tokens"],r["layout"]) for r in d["rows"]]==expected,"row coverage")
    totals=dict(original=0,fixed1=0,fixed4=0)
    for r in d["rows"]:
        expected_rpb=min(4,1<<(((r["tokens"]*32+375)//376)-1).bit_length())
        require(r["dynamic_rows_per_block"]==expected_rpb,"dynamic dispatch")
        for k in totals:totals[k]+=check_metric(r[k])
    require(totals==dict(original=12,fixed1=32,fixed4=0),"unexpected tiling evidence")
    require([r["layer"] for r in d["reference"]]==[12,37] and [r["layer"] for r in d["direct_controls"]]==[12,37],"reference coverage")
    for r in d["reference"]:
        require(check_metric(r["fixed1_vs_single"]),"fixed1 singleton mismatch")
        require(not check_metric(r["fixed4_vs_single"]),"negative control missing")
        require(math.isfinite(r["independent_rel_l2"]) and 0<=r["independent_rel_l2"]<.01,"independent reference")
    for r in d["direct_controls"]:
        require(not check_metric(r["fixed4_vs_fixed1"]),"direct tiling control")
        require(r["rstd_different_elements"]==1352 and 0<r["rstd_max_abs"]<1e-4,"rstd control")
    require(d["pass_gate"] is True,"gate")
    return dict(total_rows=32,exact_original=totals["original"],exact_fixed1=totals["fixed1"],exact_fixed4=totals["fixed4"],
                original_differing_elements=sum(r["original"]["different_elements"] for r in d["rows"]),
                reference_max_rel_l2=max(r["independent_rel_l2"] for r in d["reference"]))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);a=p.parse_args()
    try:
        raw=a.report.read_bytes();require(hashlib.sha256(raw).hexdigest()==REPORT_SHA,"report digest")
        print(json.dumps(validate(json.loads(raw)),indent=2,allow_nan=False))
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID REPORT: "+str(e)+"\n")
