"""Targeted graph parity plan using exact archived V4 output references."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"benchmarks/full-model-bi"
PLAN_SHA="d36d2ad57598df5da159d83b8bf308f95a45e865dfa056aaf31d64cd5b892907"
RECORDS_SHA="a450687c5c8b2bc86fd7933847dac3b9e5439c9c8fd5055babce8971f9ca6df8"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(d):return (json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode()
def build():
    path=BASE/"qwen4_v4_regression_plan_v1.json";source=BASE/"qwen4_full_bi_v4_regression_v1_records.jsonl"
    assert sha(path)==PLAN_SHA and sha(source)==RECORDS_SHA
    old=json.loads(path.read_bytes());rows=[json.loads(s) for s in source.read_text(encoding="utf-8").splitlines()]
    assert len(rows)==len(old["calls"])==583
    for c,r in zip(old["calls"],rows):assert all(c[k]==r[k] for k in c)
    labels={"serial/"+k for k in ("arithmetic","science_en","diverse_1087","diverse_1089","diverse_2051","diverse_2052","diverse_4097","diverse_16320")}
    labels|={"duplicate2/"+k for k in ("diverse_1087","diverse_2052","diverse_16320")}
    labels|={"quad/"+k for k in ("page","budget","heterogeneous","max_context","heterogeneous_reverse")}
    selected=[i for i,r in enumerate(rows) if r["suite"]=="long" and r["trial"]==1 and
        (r["condition"] in labels or (r["condition"].startswith("mixed_pair/") and r["names"][-1] in ("diverse_1089","diverse_2052","diverse_16320"))
         or (r["condition"].startswith("reverse_pair/") and r["names"][0] in ("diverse_1089","diverse_2052","diverse_16320")))]
    assert len(selected)==22
    for width in (1,2,3,4):
        i=next(i for i,r in enumerate(rows) if r["suite"]=="frozen" and r["limit"]==1 and len(r["names"])==width)
        selected.append(i)
    calls=[];names=set()
    for i in selected:
        c=dict(old["calls"][i]);r=rows[i]
        c.update(archive_row=i,expected=r["outputs"])
        calls.append(c);names.update(c["names"])
    for name in ("arithmetic","diverse_2052"):
        i=next(i for i,r in enumerate(rows) if r["suite"]=="long" and r["condition"]=="serial/"+name)
        c=dict(suite="graph_extra",condition="duplicate3/"+name,names=[name]*3,limit=64,trial=1,forced=True,reference=False,
               archive_row=i,expected=rows[i]["outputs"]*3)
        calls.append(c);names.add(name)
    assert len(calls)==28
    assert len({(c["suite"],c["condition"],c["trial"]) for c in calls})==len(calls)
    prompts={k:old["prompts"][k] for k in sorted(names)}
    return dict(schema=1,eager_plan_sha256=PLAN_SHA,eager_records_sha256=RECORDS_SHA,prompts=prompts,calls=calls)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    assert not a.output.exists();d=build();raw=encode(d);a.output.write_bytes(raw)
    print("PLAN_SHA",hashlib.sha256(raw).hexdigest(),"CALLS",len(d["calls"]),"OUTPUTS",sum(len(c["names"]) for c in d["calls"]))
