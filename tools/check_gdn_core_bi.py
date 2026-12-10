"""Validate synthetic GDN core coverage and recompute numerical gates offline."""
import argparse
import json
import math
from pathlib import Path

PROBE_SHA = "69ac07b2d8edbcededb68e0f1d8c6baf109211ffa85850bd89e3ec15fb12455a"
BASE = {"conv", "conv_state", "recurrent_state", "output"}
PREFILL = {"q", "k", "v", "g", "beta"}
GROUPS = {"decode": [0,1], "prefill": [2,3], "mixed": [0,1,2,3]}
CONDITIONS = ("batch", "repeat", "reordered", "relocated", "strided_SD", "companions_changed")
KNOWN_SOURCES = {
    "causal_conv1d.py": "f94ea0c6a966dbbca3964a4e4c6ae381afbc8e00aee7b6084eb3c55fa2a29063",
    "fused_gdn_prefill_post_conv.py": "0dec3bfe89978bcc3974bbb184fc14beec460deb1289efb073265e2904479cef",
    "chunk.py": "f605e9b14c31813031c6d82fa97ce31e251f373ac9aa56c73556900309e986aa",
    "fused_sigmoid_gating.py": "430abe3e578b7c849f89b73835737ba6faf8d7ae6dacffaaaa306b6fc12883a5",
}


def require(c, msg):
    if not c:
        raise ValueError(msg)


def check_metric(d):
    require(type(d["exact"]) is bool and type(d["finite"]) is bool, "invalid boolean metric")
    x=d["rel_l2"]
    require(type(x) in (float,int) and math.isfinite(x) and x>=0, "invalid relative L2")
    require(not d["exact"] or x==0, "exact metric with nonzero error")


def good(d):
    return d["exact"] and d["finite"]


def validate(doc):
    require("error" not in doc, "worker error")
    require(doc["capability"]==[12,0] and "RTX PRO 6000" in doc["device"], "hardware")
    require(doc["probe_sha256"]==PROBE_SHA and doc["seed"]==20261207 and doc["lengths"]==[1,1,65,129], "fixture")
    require(doc["shape"]==dict(key_heads=16,value_heads=32,key_dim=128,value_dim=128,width=4), "shape")
    require(all(doc["source_sha256"].get(k)==v for k,v in KNOWN_SOURCES.items()), "pinned runtime mismatch")
    require(type(doc["fused_supported"]) is bool, "missing fused support verdict")
    expected=[]
    for g, order in GROUPS.items():
        for c in CONDITIONS:
            ids=order[:1] if c=="companions_changed" else (
                ([1,0,3,2] if g=="mixed" else list(reversed(order))) if c=="reordered" else order)
            expected.extend((g,c,i,"split","SD" if c=="strided_SD" else "DS") for i in ids)
    for c,ids in (("shared_conv",[0,1,2,3]),("packed_decode",[0,1]))+((("fused_prefill",[2,3]),) if doc["fused_supported"] else ()):
        expected.extend(("route_control",c,i,c,"DS") for i in ids)
    rows=doc["rows"]
    require(expected==[(r["group"],r["condition"],r["request"],r["route"],r["layout"]) for r in rows], "coverage mismatch")
    for r in rows:
        required=BASE | (PREFILL if r["request"]>=2 else set())
        if r["route"]=="fused_prefill":required=required-{"conv"}
        require(set(r["checks"])==required and type(r["slots_untouched"]) is bool, "incomplete row")
        for d in r["checks"].values():check_metric(d)
    references=doc["conv_reference"]
    require([(r["request"],r["mode"]) for r in references]==[(i,"decode" if i<2 else "prefill") for i in range(4)], "reference coverage")
    for r in references:
        check_metric(r["conv"]);check_metric(r["state"])
    ref_ok=all(r["conv"]["finite"] and r["conv"]["rel_l2"]<=.025 and good(r["state"]) for r in references)
    def exact(r):
        return r["slots_untouched"] and all(good(x) for x in r["checks"].values())
    summary={}
    for g in sorted({r["group"] for r in rows}):
        rs=[r for r in rows if r["group"]==g]
        s=dict(rows=len(rs),exact=sum(exact(r) for r in rs),
               per_field={k:dict(n=sum(k in r["checks"] for r in rs),exact=sum(r["checks"][k]["exact"] for r in rs if k in r["checks"])) for k in sorted({k for r in rs for k in r["checks"]})})
        require(doc["groups"][g]==s, "group summary mismatch")
        summary[g]=s
    require(set(summary)==set(doc["groups"]), "unexpected summary")
    candidates=[r for r in rows if r["route"]=="split"]
    controls={}
    for c in ("shared_conv","packed_decode","fused_prefill"):
        rs=[r for r in rows if r["route"]==c]
        if rs:
            controls[c]={"exact_rows":sum(exact(r) for r in rs),"total":len(rs),
                         "nonexact_fields":sorted({k for r in rs for k,v in r["checks"].items() if not good(v)})}
    return dict(candidate_exact=sum(exact(r) for r in candidates),candidate_total=len(candidates),
                candidate_gate=all(exact(r) for r in candidates) and ref_ok,conv_reference_gate=ref_ok,
                conv_reference_max_rel_l2=max(r["conv"]["rel_l2"] for r in references),
                controls=controls,groups=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    try:
        print(json.dumps(validate(json.loads(a.report.read_bytes())),indent=2))
    except (ValueError,KeyError,TypeError,OSError) as exc:
        p.exit(1,f"INVALID REPORT: {exc}\n")
