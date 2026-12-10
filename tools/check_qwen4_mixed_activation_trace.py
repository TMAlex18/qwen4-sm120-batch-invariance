"""Validate the targeted activation trace and identify earliest shared differing checkpoints.

Hashes describe captured request slices, not inaccessible full model tensors.
A missing hook is reported separately from a numerical mismatch.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from check_regression import exact_output, exact_step, require

ROOT=Path(__file__).resolve().parents[1]
PROBE_SHA="2b630314a4b556947c28d8a342edeb7bd2603b202bff8b57249b270aafc2bb1d"
FIXTURE_SHA="b911bc281b1c10cb4cbe9de9f42d9defb56457bc5f4f9ba1744afcc7d5aafed4"
RECORDS_SHA="31af734de9897685bc259b48d95503d20536e3246ef58cf04862b1e0feabf61e"
SMOKE_SHA="2dbabd3bd6062e6c70f593e68b2e9c5be3b0c64b974c578a98f9af51d60b04e3"
GDN_LAYERS=[i for i in range(40) if (i+1)%4!=0]
QSA_LAYERS=[i for i in range(40) if (i+1)%4==0]

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def equal(a,b):
    return exact_output(a,b) and a["finish"]==b["finish"]

def event_map(events):
    m={}
    for e in events:
        require(set(e)=={"key","shape","dtype","sha256"},"event schema")
        k=e["key"]
        require(isinstance(k,str) and k not in m,"duplicate event")
        require(isinstance(e["shape"],list) and all(type(x) is int and x>=0 for x in e["shape"]),"event shape")
        require(isinstance(e["dtype"],str) and e["dtype"].startswith("torch."),"event dtype")
        require(bool(re.fullmatch("[0-9a-f]{64}",e["sha256"])),"event digest")
        m[k]=e
    return m

def validate_step(s,i,prompt,capture):
    require(s["step"]==i and s["hi"]-s["lo"]==(prompt if i==0 else 1),"target row width")
    require(0<=s["lo"]<s["hi"]<=s["tokens"],"target row bounds")
    require(s["num_prefills"]>=0 and s["num_decodes"]>=0,"phase")
    require(s["num_prefills"]>0 if i==0 else s["num_decodes"]>0,"target mode")
    m=event_map(s["events"])
    require("model.output#0" in m,"missing model output")
    for j in range(40):
        prefix=f"L{j:02d}/"
        require(prefix+"input.hidden_states#0" in m and prefix+"output.0#0" in m,"layer coverage")
    for j in GDN_LAYERS:
        prefix=f"L{j:02d}/gdn."
        fields=["qkv","b","a","core_out","conv_state_after","recurrent_state_after"]
        if i:fields+=["conv_state_before","recurrent_state_before","conv_decode_out","recurrent_q","recurrent_k","recurrent_v","recurrent_out"]
        require(all(prefix+f+"#0" in m for f in fields),"GDN checkpoint coverage "+prefix)
    return m

def compare_steps(ref,actual):
    a=event_map(ref["events"]);b=event_map(actual["events"])
    common=[k for k in a if k in b]
    unequal=[k for k in common if a[k]!=b[k]]
    actual_order=[k for k in b if k in a]
    first_ref=unequal[0] if unequal else None
    first_actual=next((k for k in actual_order if a[k]!=b[k]),None)
    return dict(step=ref["step"],common_events=len(common),different_events=len(unequal),
        first_reference_order=first_ref,first_actual_order=first_actual,
        first_reference_event=a[first_ref] if first_ref else None,
        first_actual_event=b[first_actual] if first_actual else None,
        missing_from_reference=[k for k in b if k not in a],
        missing_from_candidate=[k for k in a if k not in b],
        first_differing_events=unequal[:12])

def validate(path,fixture_path):
    d=json.loads(path.read_bytes());f=json.loads(fixture_path.read_bytes())
    require(d.get("status")=="completed" and "error" not in d,"trace incomplete")
    require(d["probe_sha256"]==PROBE_SHA and d["fixture_sha256"]==sha(fixture_path)==FIXTURE_SHA,"trace/fixture fingerprint")
    require(d["installed_source_unchanged"] is True,"installed source integrity")
    require("RTX PRO 6000" in d["device"],"device")
    smoke=ROOT/"benchmarks/full-model-bi/qwen4_full_bi_smoke_v2.json"
    require(sha(smoke)==SMOKE_SHA,"smoke fingerprint")
    old=json.loads(smoke.read_bytes())
    require(all(d[k]==old[k] for k in ("overlay","params","actual_config","checkpoint_revision","cases_sha256")),"configuration changed")
    records=ROOT/"benchmarks/full-model-bi/qwen4_full_bi_regression_v1_records.jsonl"
    require(sha(records)==RECORDS_SHA,"source regression digest")
    prior={}
    for line in records.read_text(encoding="utf-8").splitlines():
        r=json.loads(line)
        if r["condition"] in f["outputs"]:prior[r["condition"]]=r["outputs"]
    require(set(prior)==set(f["outputs"]),"fixture provenance")
    for name,outs in f["outputs"].items():
        require(len(outs)==len(prior[name]) and all(equal(a,b) for a,b in zip(outs,prior[name])),"fixture outputs")
    runs=d["diagnostic_runs"];require(len(runs)==8,"run count")
    expected=[]
    for target,n in (("arithmetic",513),("science_en",961)):
        long=f"mixed_long_{n}";pair=f"mixed_pair/{target}/{long}"
        expected.extend([(target+"/control",[target,long],target,False,pair),
            (target+"/serial",[target],target,True,"mixed_ref/"+target),
            (target+"/pair",[target,long],target,True,pair),
            (target+"/reverse",[long,target],target,True,f"mixed_pair/{long}/{target}")])
    by={};bad_repro=[]
    for r,(label,names,target,traced,exp) in zip(runs,expected):
        require((r["label"],r["names"],r["target"],r["instrumented"])==(label,names,target,traced),"run identity")
        require(len(r["outputs"])==len(names),"output coverage")
        verdict=[equal(a,b) for a,b in zip(r["outputs"],f["outputs"][exp])]
        require(verdict==r["prior_exact"],"reproduction verdict")
        if not all(verdict):bad_repro.append(label)
        cap=5 if target=="arithmetic" else 7
        require(r["capture_steps"]==cap,"capture length")
        if traced:
            require(set(r["steps"])=={str(i) for i in range(cap)},"step coverage")
            for i in range(cap):
                validate_step(r["steps"][str(i)],i,40 if target=="arithmetic" else 35,cap)
        else:require(not r["steps"],"control unexpectedly traced")
        by[label]=r
    analyses=[]
    for target in ("arithmetic","science_en"):
        ref=by[target+"/serial"]
        for label in (target+"/pair",target+"/reverse"):
            a=by[label];idx=a["names"].index(target)
            ref_out=ref["outputs"][0];out=a["outputs"][idx]
            bad=[i for i,(x,y) in enumerate(zip(ref_out["top"],out["top"])) if not exact_step(x,y)]
            first_token=next((i for i,(x,y) in enumerate(zip(ref_out["ids"],out["ids"])) if x!=y),None)
            stages=[compare_steps(ref["steps"][str(i)],a["steps"][str(i)]) for i in range(ref["capture_steps"])]
            analyses.append(dict(label=label,first_logprob_difference=bad[0] if bad else None,
                first_token_difference=first_token,first_differing_traced_step=next((x["step"] for x in stages if x["different_events"]),None),
                steps=stages))
    return dict(reproduced_prior_outputs=not bad_repro,nonreproduced_runs=bad_repro,comparisons=analyses)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path);p.add_argument("fixture",type=Path);a=p.parse_args()
    try:d=validate(a.report,a.fixture)
    except (ValueError,KeyError,TypeError,OSError) as e:p.exit(1,"INVALID TRACE: "+str(e)+"\n")
    print(json.dumps(d,indent=2,allow_nan=False))
    raise SystemExit(0 if d["reproduced_prior_outputs"] else 2)
