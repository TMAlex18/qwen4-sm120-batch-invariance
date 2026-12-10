"""Build a fixed Top-K microbenchmark plan from archived component shape observations."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"benchmarks/performance-sm120/component-profile-v1/validation.json"
SRC_SHA="daade148e46032260645532ab10da88a1cab56e2de435546b77e0e6ea2bd1bff"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def encode(x):return (json.dumps(x,indent=2,allow_nan=False)+"\n").encode()
def build():
    assert sha(SRC)==SRC_SHA
    d=json.loads(SRC.read_bytes())
    counts=Counter((r["rows"],r["width"],r["prefill"]) for s in d["reports"]["bi_eager"]["steps"] for r in s["topk_shapes"])
    assert len(counts)==16 and sum(counts.values())==390
    cases=[]
    for (m,w,prefill),count in sorted(counts.items()):
        patterns=["under"] if w<=512 else ["under","competitive"]+(["mixed"] if m>1 else [])
        for pattern in patterns:
            cases.append(dict(name=f"{'pre' if prefill else 'dec'}_{m}_{w}_{pattern}",rows=m,width=w,prefill=prefill,observed_shape_calls=count,pattern=pattern,graph=not prefill))
    return dict(schema=1,source_sha256=SRC_SHA,scope="observed V4 256 score geometries; synthetic score values and visibility distributions, not captured activations",
        seed=202612105,blocks=5,inner=30,graph_inner=50,cases=cases)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);a=p.parse_args();d=build()
    with a.output.open("xb") as f:f.write(encode(d))
    print("PLAN",len(d["cases"]),sum(x["graph"] for x in d["cases"]),sha(a.output))
