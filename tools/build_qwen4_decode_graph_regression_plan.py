"""Full graph regression plan retaining every V4 Eager call and output identity.

Only compact fingerprints travel to the worker. The independent validator
also compares the complete raw outputs with the hash-pinned Eager archive.
"""
import argparse
import hashlib
import json
from pathlib import Path

from build_qwen4_decode_graph_smoke_plan import ROOT, BASE, PLAN_SHA, RECORDS_SHA, sha, encode

def fingerprint(o):
    # float.hex preserves exact binary64 values, including signed zero.
    top=[[[int(k),float(v).hex()] for k,v in sorted(d.items(),key=lambda p:int(p[0]))] for d in o["top"]]
    ids=hashlib.sha256(encode(o["ids"])).hexdigest()
    full=hashlib.sha256(encode([o["ids"],o["finish"],top])).hexdigest()
    return dict(ids_sha256=ids,output_sha256=full)

def build():
    path=BASE/"qwen4_v4_regression_plan_v1.json"
    source=BASE/"qwen4_full_bi_v4_regression_v1_records.jsonl"
    assert sha(path)==PLAN_SHA and sha(source)==RECORDS_SHA
    old=json.loads(path.read_bytes())
    rows=[json.loads(s) for s in source.read_text(encoding="utf-8").splitlines()]
    assert len(old["calls"])==len(rows)==583
    calls=[]
    for i,(c,r) in enumerate(zip(old["calls"],rows)):
        assert all(c[k]==r[k] for k in c)
        assert len(r["outputs"])==len(c["names"])
        calls.append(dict(c,archive_row=i,expected=[fingerprint(o) for o in r["outputs"]]))
    assert sum(len(c["names"]) for c in calls)==1162
    return dict(schema=1,eager_plan_sha256=PLAN_SHA,eager_records_sha256=RECORDS_SHA,prompts=old["prompts"],calls=calls)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    assert not a.output.exists()
    d=build();raw=encode(d);a.output.write_bytes(raw)
    print("PLAN_SHA",hashlib.sha256(raw).hexdigest(),"CALLS",len(d["calls"]),"OUTPUTS",sum(len(c["names"]) for c in d["calls"]))
