"""Frozen warmed performance workload for pristine and experimental BI paths."""
import argparse,hashlib,json,random
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CASES_SHA="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"
MODES=["off_eager","bi_eager","bi_graph"]
LENGTHS=(128,1024,4096,8193,16320)
SEED=20261214
WARMUPS=2
ROUNDS=5

def encode(d):return (json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode()
def build():
    raw=(ROOT/"benchmarks/baseline/cases.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==CASES_SHA
    cases=json.loads(raw)
    primary=[r["ids"] for r in cases if r["family"]=="primary"]
    assert len(primary)==8
    bank=[[t for t in ids if 0<=t<248000] for ids in primary]
    assert all(bank)
    prompts={}
    def prompt(n,i):
        k=f"p{n}_{i}"
        if k not in prompts:
            tail=primary[i]
            rng=random.Random(SEED+n*11+i)
            filler=[]
            while len(filler)<n-len(tail):
                order=list(range(len(bank)));rng.shuffle(order)
                for j in order:filler.extend(bank[j])
            prompts[k]=filler[:n-len(tail)]+tail
            assert len(prompts[k])==n
        return k
    profiles=[]
    def add(name,lengths,g):
        profiles.append(dict(name=name,prompts=[prompt(n,i) for i,n in enumerate(lengths)],output_tokens=g))
    for n,b in ((128,1),(1024,1),(1024,4),(4096,1),(4096,4),(16320,1)):
        add(f"prefill_{n}_b{b}",[n]*b,1)
    for n,b in ((128,1),(128,2),(128,4),(4096,1),(4096,4),(16320,1),(16320,4)):
        add(f"generate_{n}_b{b}",[n]*b,64)
    add("mixed_128_8193",[128,8193],64)
    assert len(profiles)==14
    orders=[]
    for i in range(ROUNDS):
        order=list(range(len(profiles)));random.Random(SEED+1000+i).shuffle(order);orders.append(order)
    assert all(len(prompts[k])+p["output_tokens"]<=16384 for p in profiles for k in p["prompts"])
    return dict(schema=1,seed=SEED,modes=MODES,warmups=WARMUPS,rounds=ROUNDS,profiles=profiles,prompts=prompts,orders=orders,
                sampling=dict(temperature=0,ignore_eos=True,detokenize=False,seed=0),max_context=16384)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    assert not a.output.exists()
    d=build();raw=encode(d);a.output.write_bytes(raw)
    print("PERF_PLAN",hashlib.sha256(raw).hexdigest(),len(d["profiles"]),len(d["prompts"]))
    tokens=sum(len(d["prompts"][k]) for p in d["profiles"] for k in p["prompts"])
    print("INPUT_TOKENS_PER_ROUND",tokens,"TIMED_CALLS_PER_MODE",len(d["profiles"])*ROUNDS)
