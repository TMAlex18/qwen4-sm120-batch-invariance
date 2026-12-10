"""Build a bounded diagnostic step selection from the accepted warmed suite."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/"benchmarks/performance-sm120/g4-r2-20261210"
MODES=("off_eager","bi_eager")
PROFILES=("prefill_4096_b4","generate_128_b1","generate_128_b4","generate_4096_b4","generate_16320_b4","mixed_128_8193")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def encode(x):return (json.dumps(x,indent=2,allow_nan=False)+"\n").encode()
def phase(s):
    pre=any(p<q for _,p,q,n in s);dec=any(p>=q for _,p,q,n in s)
    return "mixed" if pre and dec else "prefill" if pre else "decode"
def signature(s):return tuple(tuple(row) for row in s)
def evenly(xs,n):
    if len(xs)<=n:return xs
    return [xs[i] for i in sorted({round(j*(len(xs)-1)/(n-1)) for j in range(n)})]
def build():
    data={m:json.loads((ARCHIVE/(m+".json")).read_bytes()) for m in MODES}
    journal=json.loads((ARCHIVE/"supervisor.json").read_bytes())
    assert journal["status"]=="completed"
    for m in MODES:assert sha(ARCHIVE/(m+".json"))==next(r["report_sha256"] for r in journal["runs"] if r["mode"]==m)
    out=[]
    for name in PROFILES:
        samples={m:next(r for r in data[m]["warmups"] if r["repeat"]==0 and r["profile"]==name) for m in MODES}
        steps={m:samples[m]["steps"] for m in MODES}
        selected={m:[] for m in MODES};pairs=[]
        for ph in ("prefill","mixed","decode"):
            ix={m:[i for i,s in enumerate(steps[m]) if phase(s)==ph] for m in MODES}
            maps={m:{signature(steps[m][i]):i for i in ix[m]} for m in MODES}
            common=[i for i in ix[MODES[0]] if signature(steps[MODES[0]][i]) in maps[MODES[1]]]
            for i in evenly(common,3 if ph=="decode" else 2):
                j=maps[MODES[1]][signature(steps[MODES[0]][i])]
                key=f"{name}/{ph}/pair-{len(pairs)}"
                pairs.append(dict(key=key,phase=ph,off_eager=i,bi_eager=j))
                for m,idx in zip(MODES,(i,j)):
                    selected[m].append(dict(step=idx,phase=ph,kind="matched",pair=key,rows=steps[m][idx]))
            # Characterize genuinely different mixed shapes separately.
            if ph=="mixed":
                for m,other in (MODES,MODES[::-1]):
                    unmatched=[i for i in ix[m] if signature(steps[m][i]) not in maps[other]]
                    for idx in evenly(unmatched,2):
                        selected[m].append(dict(step=idx,phase=ph,kind="unmatched",pair=None,rows=steps[m][idx]))
        for m in MODES:
            selected[m].sort(key=lambda x:x["step"])
            assert len({r["step"] for r in selected[m]})==len(selected[m]) and len(selected[m])<=10
        out.append(dict(name=name,selected=selected,pairs=pairs,
            expected_steps={m:steps[m] for m in MODES},
            expected_ids={m:[r["ids"] for r in samples[m]["requests"]] for m in MODES}))
    return dict(schema=1,source_run="g4-r2-20261210",source_reports={m:sha(ARCHIVE/(m+".json")) for m in MODES},
        benchmark_plan_sha256="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56",
        modes=list(MODES),warmups=2,profiles=out)
if __name__=="__main__":
    import sys
    dest=Path(sys.argv[1]);assert not dest.exists()
    dest.write_bytes(encode(build()))
    print("PROFILE_PLAN_SHA",sha(dest))
