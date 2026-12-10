"""Deterministic current-reference diagnostic plan, including prior exact step overlap."""
import json,hashlib
from pathlib import Path
from collections import Counter
import build_qwen4_component_profile_plan as prior
ROOT=prior.ROOT
ARCH=ROOT/"benchmarks/performance-sm120"
MODES=("bi_eager","bi_graph","off_eager")
PROFILES=prior.PROFILES+("prefill_16320_b1","generate_16320_b1")
REFS={
    "off_eager":(ARCH/"g4-r2-20261210/off_eager.json","fedf68bd1425d5b4fd21e5a15450af611d4d80dc6c919186bbb9e40f30b93d18"),
    "bi_eager":(ARCH/"threshold-performance-v1/bi_eager.json","b5c872722ea5913e4cedce428840160c67796d332c8a0394bcc9e1c44bdbdd77"),
    "bi_graph":(ARCH/"threshold-graph-performance-v1/bi_graph.json","41638efd5e46d0f8d53701701976b630c404ddb03f453384c9ffa51f0fb8dea1"),
}
PREV=ARCH/"component-profile-v1/validation.json"
encode=prior.encode
sha=prior.sha
def load(p):return json.loads(p.read_bytes())
def build():
    old=prior.build()
    oldp={p["name"]:p for p in old["profiles"]}
    assert sha(ARCH/"qwen4_component_profile_plan_v1.json")=="8cf40c4ce9288fb3d777d8cc4c9a740c9217b6e6a575c965f519180fac32b523"
    refs={m:load(p) for m,(p,h) in REFS.items() if sha(p)==h}
    assert set(refs)==set(MODES)
    for m,d in refs.items():
        assert d["status"]=="completed" and d["completed_timed"]==70
        p,h=REFS[m];j=load(p.parent/("supervisor.json" if m=="off_eager" else "journal.json"))
        row=next(x for x in j["runs"] if x["mode"]==m) if m=="off_eager" else j["run"]
        assert j["status"]=="completed" and row["report_sha256"]==h
    out=[]
    for name in PROFILES:
        samples={m:next(x for x in d["warmups"] if x["repeat"]==0 and x["profile"]==name) for m,d in refs.items()}
        steps={m:x["steps"] for m,x in samples.items()}
        assert steps["bi_eager"]==steps["bi_graph"]
        assert [r["ids"] for r in samples["bi_eager"]["requests"]]==[r["ids"] for r in samples["bi_graph"]["requests"]]
        maps={m:{prior.signature(s):i for i,s in enumerate(x)} for m,x in steps.items()}
        assert all(len(maps[m])==len(steps[m]) for m in MODES)
        chosen={m:set() for m in MODES}
        # Preserve every still-exact old observation; add evenly distributed
        # current phase representatives. Do not pair by merely equal token count.
        prev=oldp.get(name)
        for m in ("bi_eager","off_eager"):
            if prev:
                for oldmode in ("off_eager","bi_eager"):
                    for x in prev["selected"][oldmode]:
                        sig=prior.signature(x["rows"])
                        if sig in maps[m]:chosen[m].add(maps[m][sig])
            for ph in ("prefill","mixed","decode"):
                candidates=[i for i,s in enumerate(steps[m]) if prior.phase(s)==ph]
                chosen[m].update(prior.evenly(candidates,3))
        common={prior.signature(steps[m][i]) for m in ("bi_eager","off_eager") for i in chosen[m]}
        common={x for x in common if all(x in maps[m] for m in MODES)}
        for m in ("bi_eager","off_eager"):chosen[m].update(maps[m][x] for x in common)
        chosen["bi_graph"]=set(chosen["bi_eager"])
        selected={}
        for m in MODES:
            rows=[]
            for i in sorted(chosen[m]):
                st=steps[m][i];sig=prior.signature(st);ph=prior.phase(st)
                # Pair IDs are grounded in full scheduler rows, not just width.
                key=name+"/"+hashlib.sha256(encode(st)).hexdigest()[:16]
                rows.append(dict(step=i,phase=ph,rows=st,key=key,execution="graph" if m=="bi_graph" and ph=="decode" else "eager",
                    matched_off=sig in common))
            assert rows and len(rows)<=24
            selected[m]=rows
        out.append(dict(name=name,selected=selected,expected_steps=steps,expected_replays={m:samples[m]["replays"] for m in MODES},
                        expected_ids={m:[r["ids"] for r in samples[m]["requests"]] for m in MODES}))
    return dict(schema=2,modes=list(MODES),warmups=2,repeats=2,source_reports={m:h for m,(p,h) in REFS.items()},
                old_profile_validation_sha256=sha(PREV),benchmark_plan_sha256="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56",
                profiles=out)
if __name__=="__main__":
    import sys
    p=Path(sys.argv[1]);d=build()
    with p.open("xb") as f:f.write(encode(d))
    print("PLAN_SHA",sha(p))
    for m in MODES:
        rows=[r for s in d["profiles"] for r in s["selected"][m]]
        print(m,len(rows),dict(Counter((x["phase"],x["execution"]) for x in rows)),sum(x["matched_off"] for x in rows))
