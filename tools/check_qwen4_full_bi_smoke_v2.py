"""Independently verify the constrained full-model Qwen4 BI smoke report."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="2d80faf0a82b89cebb71d6450bbe7fd7833bc5e9dc68867e4191f81316926e2b"
CASES_SHA="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"
REVISION="849378c8db0d4537b7c6731738147378729d8920"
KEYS=["arithmetic","science_en","translation","geography"]
PLAN=[]
for k in KEYS:PLAN.append(("serial/"+k,[k],1,True,True))
for k in KEYS:PLAN.append(("duplicate/"+k,[k]*4,1,False,True))
PLAN += [("mixed",KEYS,1,False,True),("mixed_reverse",KEYS[::-1],1,False,True),("mixed_repeat",KEYS,1,False,True)]
for k in ("arithmetic","science_en"):
    PLAN.extend([("serial8/"+k,[k],8,True,False),("duplicate8/"+k,[k]*4,8,False,False)])
PLAN.append(("mixed8",["arithmetic","science_en"],8,False,False))
for n in (65,129,193,257):
    k=f"boundary_{n}"
    PLAN.extend([("serial/"+k,[k],1,True,False),("boundary_pair/"+k,[k,k],1,False,False)])
PLAN.append(("boundary_mixed",["boundary_257","boundary_129","arithmetic","geography"],1,False,False))


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate(d):
    require(d.get("status")=="completed" and "error" not in d,"run incomplete")
    require(d["checkpoint_revision"]==REVISION,"checkpoint revision")
    require(d["probe_sha256"]==PROBE_SHA and d["cases_sha256"]==CASES_SHA,"probe or case fingerprint")
    require("RTX PRO 6000" in d["device"],"GPU")
    require(d["installed_source_unchanged"] is True,"source integrity")
    sys.path.insert(0,str(ROOT/"tools"))
    import build_qwen4_bi_indexer_candidate as builder
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        expected=builder.build(Path(tmp)/"overlay")["files"]
    require(d["overlay"]==expected,"overlay manifest mismatch")
    c=d["actual_config"]
    require(c["text_config"]=="Qwen4ExpTextConfig" and c["gdn_prefill_backend"]=="triton"
            and c["graph"].split(".")[-1]=="NONE" and c["max_num_batched_tokens"]==256
            and c["async_scheduling"] is False and c["prefix_caching"] is False
            and c["speculative_config"] is None,"actual config mismatch")
    require(sha(ROOT/"benchmarks/baseline/cases.json")==CASES_SHA,"local cases hash")
    p={x["name"]:x["ids"] for x in json.loads((ROOT/"benchmarks/baseline/cases.json").read_bytes()) if x["family"]=="primary" and x["name"] in KEYS}
    seed=p["arithmetic"];filler=[x for x in seed if 0<=x<248000]
    for n in (65,129,193,257):
        extra=n-len(seed)
        p[f"boundary_{n}"]=(filler*((extra+len(filler)-1)//len(filler)))[:extra]+seed
    require(d["prompt_lengths"]=={k:len(v) for k,v in p.items()},"prompt lengths")
    require(d["prompt_sha256"]=={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in p.items()},"prompt hashes")
    rows=d["rows"]
    require(len(rows)==len(PLAN)==25,"plan coverage")
    refs={};totals=dict(calls=len(rows),comparisons=0,token_exact=0,logprobs_exact=0,route_exact=0,mixed_gdn_calls=0,indexer_calls=0,ple_calls=0)
    bad=[]
    for r,(label,names,n,reference,short) in zip(rows,PLAN):
        require((r["label"],r["names"],r["limit"],r["reference"],r["one_iteration_expected"])==(label,names,n,reference,short),"unexpected call "+label)
        require(len(r["outputs"])==len(r["checks"])==len(names),"output coverage "+label)
        tr=r["trace"];m=r["metrics"]
        require(all(type(v) is int and v>=0 for v in tr.values()),"invalid trace")
        route_ok=(tr.get("qsa_calls",0)>0 and tr.get("gdn_calls",0)>0
                  and tr.get("qsa_calls")==tr.get("qsa_fixed2")
                  and tr.get("gdn_calls")==tr.get("gdn_candidate")
                  and tr.get("indexer_calls",0)>0 and tr.get("indexer_calls")==tr.get("indexer_candidate")
                  and tr.get("ple_calls",0)>0 and tr.get("ple_calls")==tr.get("ple_candidate")
                  and not tr.get("scheduler_other",0) and tr.get("schedule_calls",0)>0)
        nocache=all(m.get(k,0)==0 for k in ("vllm:prefix_cache_hits","vllm:spec_decode_num_draft_tokens","vllm:spec_decode_num_accepted_tokens"))
        one=not short or m.get("iterations")==1
        require(r["route_ok"] is route_ok and r["no_cache_or_spec"] is nocache and r["one_iteration_ok"] is one,"route/metric verdict "+label)
        totals["route_exact"]+=route_ok;totals["mixed_gdn_calls"]+=tr.get("gdn_mixed",0)
        totals["indexer_calls"]+=tr.get("indexer_calls",0)
        totals["ple_calls"]+=tr.get("ple_calls",0)
        ok=route_ok and nocache and one
        for k,o,z in zip(names,r["outputs"],r["checks"]):
            require(len(o["ids"])==len(o["top_bits"])==n,"token count "+label)
            require(all(type(t) is int and t>=0 for t in o["ids"]),"token schema")
            for token,t in zip(o["ids"],o["top_bits"]):
                require(len(t)>=20 and str(token) in t,"logprob coverage")
                for v in t.values():
                    require(isinstance(v,str) and len(v)==16 and math.isfinite(struct.unpack("!d",bytes.fromhex(v))[0]),"nonfinite/invalid logprob bits")
            if reference:
                require((k,n) not in refs,"duplicate reference")
                refs[k,n]=o
            ref=refs[k,n]
            got=dict(name=k,ids_exact=o["ids"]==ref["ids"],logprobs_exact=o["top_bits"]==ref["top_bits"],finish_exact=o["finish"]==ref["finish"])
            require(z==got,"incorrect reported comparison "+label)
            if not reference:
                totals["comparisons"]+=1;totals["token_exact"]+=got["ids_exact"];totals["logprobs_exact"]+=got["logprobs_exact"]
            ok &= all(got[x] for x in ("ids_exact","logprobs_exact","finish_exact"))
        if not ok:bad.append(label)
    require(totals==d["summary"],"summary mismatch")
    passed=not bad
    require(d["pass_gate"] is passed,"gate mismatch")
    return dict(**totals,gate_pass=passed,failed_calls=bad)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("report",type=Path);args=a.parse_args()
    try:result=validate(json.loads(args.report.read_bytes()))
    except (ValueError,KeyError,TypeError,OSError,struct.error) as exc:a.exit(1,"INVALID REPORT: "+str(exc)+"\n")
    print(json.dumps(result,indent=2))
    sys.exit(0 if result["gate_pass"] else 2)
