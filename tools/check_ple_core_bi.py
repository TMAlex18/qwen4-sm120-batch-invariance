"""Independent checker for pinned PLE non-spec core regression."""
import argparse, hashlib, json, math
from pathlib import Path

PROBE="c6a8c3b473f77265446571257a1789811bba2c40e2c50c2ce4b2b6d253c9bb12"
SOURCES={
 "vllm.models.qwen4_exp.nvidia.ple_layer":"b344ea19def91955d54e43df517b605f39d5029ffb7332c43e8676699ee49bbd",
 "vllm.models.qwen4_exp.common.ops.ple":"02007290ab1a692d3a187501fb0943b7ce3676bc8ace463dedd98cd92e4cdd33",
 "vllm.v1.attention.backends.short_conv_attn":"81bd351db1041cd6d192ceeae3b3969da843e6eb419de7c539fcc9be30891c3f",
 "vllm.v1.attention.backends.mamba_attn":"b91d654fff31c2119a22e47ebbfc34bc1f03ab869c3f0efcdb69dc92cee4e75c"}
PARTITIONS=[(65,[64,1],False,True),(129,[64,65],False,False),(193,[64,64,65],False,False),
 (129,[64,65],True,False),(65,[64,1],True,True),(3,[1,2],False,False),(9,[2,7],True,False)]
def need(ok,msg):
    if not ok:raise ValueError(msg)
def exact(m):
    need(type(m["exact"]) is bool and type(m["finite"]) is bool and math.isfinite(m["rel_l2"]) and m["rel_l2"]>=0,"invalid metric")
    need(not m["exact"] or m["rel_l2"]==0.0,"nonzero exact metric")
    return m["exact"] and m["finite"]
def validate(d):
    need("error" not in d,"worker error")
    need(d["probe_sha256"]==PROBE and d["sources"]==SOURCES,"source/probe hash")
    need(d["capability"]==[12,0] and "RTX PRO 6000" in d["device"],"GPU")
    need(d["shape"]==dict(hidden=2048,channels=8192,width=4,dilation=3,state=9),"geometry")
    need(d["lengths"]==[1,1,65,129] and d["prior"]==[67,0,0,64] and d["seed"]==20261208,"fixture")
    expected=[]
    for g,order in (("decode",[0]),("prefill",[1,2,3]),("mixed",[0,1,2,3])):
        for c in ("batch","repeat","reordered","relocated","strided_SD","companions_changed"):
            ids=order[:1] if c=="companions_changed" else ([0,3,2,1] if g=="mixed" else order[::-1]) if c=="reordered" else order
            expected.extend((g,c,i) for i in ids)
    rs=d["rows"];need(len(rs)==len(expected)==43,"row count")
    need([(r["group"],r["condition"],r["request"]) for r in rs]==expected,"row coverage")
    scores=[]
    for r in rs:
        need(set(r["checks"])=={"gate","conv_input","output","state"},"field coverage")
        scores.append(all(exact(v) for v in r["checks"].values()) and r["slots_untouched"] is True)
    refs=d["reference"];need([r["request"] for r in refs]==list(range(4)),"reference coverage")
    ps=d["partitions"];need([(r["length"],r["parts"],r["has_prior"],r["tail_decode"]) for r in ps]==PARTITIONS,"partition coverage")
    partitions=[exact(r["output"]) and exact(r["state"]) and r["state_reference"] is True for r in ps]
    passed=all(scores) and all(partitions) and all(r["state_exact"] is True for r in refs)
    need(d["pass_gate"] is passed,"gate mismatch")
    return dict(exact_rows=sum(scores),total_rows=len(rs),partition_exact=sum(partitions),partition_total=len(ps),
        state_refs_exact=sum(r["state_exact"] is True for r in refs),gate_pass=passed)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);a=p.parse_args()
    try:print(json.dumps(validate(json.loads(a.report.read_bytes())),indent=2))
    except (KeyError,TypeError,ValueError,OSError) as e:p.exit(1,"INVALID REPORT: "+str(e)+"\n")
