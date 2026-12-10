"""Frozen V3 regression plus diverse V4 16K long-generation workload.

Synthetic long token contexts are for numerical reproducibility, not quality.
No tokenizer/network dependencies in this deterministic plan generator.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from check_qwen4_full_bi_regression import plan_for as short_plan

ROOT=Path(__file__).resolve().parents[1]
CASES_SHA="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"
LENGTHS=(1087,1088,1089,2047,2048,2051,2052,2177,4097,8193,16320)
ANCHORS=("arithmetic","science_en","coding","writing")
SEED=20261213

def build(cases):
    prompts,short=short_plan(cases)
    primary=[(r["name"],r["ids"]) for r in cases if r["family"]=="primary"]
    assert len(primary)==8
    bank=[[t for t in ids if 0<=t<248000] for _,ids in primary]
    assert all(bank)
    longs=[]
    for j,n in enumerate(LENGTHS):
        name=f"diverse_{n}"
        tail=list(primary[j%len(primary)][1])
        rng=random.Random(SEED+n)
        filler=[]
        while len(filler)<n-len(tail):
            order=list(range(len(bank)));rng.shuffle(order)
            for i in order:filler.extend(bank[i])
        prompts[name]=filler[:n-len(tail)]+tail
        longs.append(name)
    calls=[]
    def add(label,names,ref=False,trial=1):
        calls.append(dict(suite="long",condition=label,names=list(names),limit=64,
                          trial=trial,forced=True,reference=ref))
    for k in [*ANCHORS,*longs]:add("serial/"+k,[k],True)
    for j,k in enumerate(longs):
        a=ANCHORS[j%len(ANCHORS)]
        add("duplicate2/"+k,[k,k])
        add("mixed_pair/"+a+"/"+k,[a,k])
        if j in (0,2,4,6,8,10):
            add("reverse_pair/"+k+"/"+a,[k,a])
    groups={
        "page":[longs[0],longs[1],longs[2],ANCHORS[0]],
        "budget":[longs[3],longs[4],longs[5],longs[6]],
        "heterogeneous":[longs[8],ANCHORS[1],longs[9],ANCHORS[2]],
        "max_context":[longs[-1]]*4,
    }
    for label,names in groups.items():add("quad/"+label,names)
    for label in ("page","heterogeneous"):
        add("quad/"+label+"_reverse",groups[label][::-1])
        add("quad/"+label,groups[label],trial=2)
    long_count=len(calls)
    for suite,label,names,n,trial in short:
        calls.append(dict(suite=suite,condition=label,names=names,limit=n,trial=trial,
                          forced=suite=="mixed",reference=False))
    assert long_count==51 and len(short)==532 and len(calls)==583
    assert all(1<=len(r["names"])<=4 and all(len(prompts[k])+r["limit"]<=16384 for k in r["names"]) for r in calls)
    assert len({(r["suite"],r["condition"],r["trial"]) for r in calls})==len(calls)
    return dict(schema=1,seed=SEED,case_sha256=CASES_SHA,prompts=prompts,calls=calls)

def encode(d):
    return (json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    raw=(ROOT/"benchmarks/baseline/cases.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==CASES_SHA and not a.output.exists()
    d=build(json.loads(raw));data=encode(d);a.output.write_bytes(data)
    print("PLAN_SHA",hashlib.sha256(data).hexdigest())
    from collections import Counter
    print("CALLS",dict(Counter(r["suite"] for r in d["calls"])))
    print("LONG_COMPARISONS",sum(len(r["names"]) for r in d["calls"] if r["suite"]=="long" and not r["reference"]))
    print("LONG_PROMPT_TOKENS",sum(len(d["prompts"][k]) for r in d["calls"] if r["suite"]=="long" for k in r["names"]))
