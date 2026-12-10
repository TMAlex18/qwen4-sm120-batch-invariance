"""Validate joint fused prepare/selection/attention evidence and actual strict calls."""
import argparse,hashlib,json,sys
from pathlib import Path
import check_qsa_indexer_long_integration as base
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
import qsa_threshold_joint_probe_v1 as w
OLD=ROOT/"benchmarks/qsa-indexer-sm120/qsa_indexer_long_integration_v1.json"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def req(ok,msg):
    if not ok:raise ValueError(msg)
def expected_steps():
    def step(lens,prior,padded=False,audit=True,attend=True):
        return dict(lens=lens,prior=prior,padded=padded,audit=audit,attend=attend)
    def history(i,chunk):
        n=base.PRIOR[i];s=0
        while s<n:
            size=min(chunk,n-s);yield step([size],[s],audit=False,attend=False);s+=size
    def final(order,cond="batch"):
        return step([base.LENS[i] for i in order],[base.PRIOR[i] for i in order],padded=cond=="padded_width")
    for i in range(4):yield from history(i,1024)
    for i in range(4):yield final([i])
    for group,order in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
        for cond in base.CONDS:
            ids=([1,0,3,2] if group=="mixed" else order[::-1]) if cond=="reordered" else order[:]
            yield final(ids,cond)
    for i,parts in base.PARTS:
        p=base.PRIOR[i]
        for n in parts:yield step([n],[p]);p+=n
    for i in (1,2,3):
        yield from history(i,511);yield final([i])
def validate(directory):
    p=directory/"report.json";d=load(p);j=load(directory/"journal.json")
    prev=load(ROOT/"benchmarks/qsa-indexer-sm120/threshold-safe-probe-v1/journal.json")
    req(j["schema"]==1 and j["status"]=="completed" and j["returncode"]==0 and j["identity"]==prev["identity"],"journal")
    req(j["prior_report_sha256"]==prev["report_sha256"]==w.PRIOR_SHA and sha(p)==j["report_sha256"] and sha(directory/"worker.log")==j["log_sha256"],"hashes")
    req(d["status"]=="completed" and d["threshold_worker_sha256"]==sha(Path(w.__file__)) and d["safe_sha256"]==w.SAFE_SHA,"candidate")
    req(sha(OLD)=="4cfb6f9805563b8669fe24d57650d5b5a02931fbcc4c7aa3a60229f9e42e9605" and sha(w.PARENT)==w.PARENT_SHA and sha(ROOT/"tools/check_qsa_indexer_long_integration.py")=="3576eaaf062485e0532d92855e842d5d67a780a997e181edf4c65f00a1d7de1b","frozen references")
    req(d["device"]==j["identity"]["gpu"],"GPU")
    original=base.validate(load(OLD));summary=base.validate(d)
    req(original["gate_pass"] and summary["tensor_comparisons"]==481,"reference coverage")
    steps=list(expected_steps());req(len(d["step_audits"])==len(steps),"actual step coverage")
    total=exact=fast=fallback=chunks=history_rows=competitive=0;fail=[]
    for i,(want,r) in enumerate(zip(steps,d["step_audits"])):
        req(all(r[k]==v for k,v in want.items()),"step identity")
        vs=[(p+t+1)//4 for p,n in zip(want["prior"],want["lens"]) for t in range(n)]
        req([v for c in r["chunks"] for v in c["visible"]]==vs,"visible coverage")
        req(sum(c["rows"] for c in r["chunks"])==len(vs),"row coverage")
        dec=sum(n==1 and p>0 for p,n in zip(want["prior"],want["lens"]))
        seen_decode=0;seen_prefill=0
        for c in r["chunks"]:
            n=c["rows"];width=c["width"];st=c["status"]
            req(type(n) is int and 1<=n<=258 and type(width) is int and 1<=width<=4896 and type(c["prefill"]) is bool,"geometry")
            req(len(st)==len(c["visible"])==n and all(type(x) is int and 0<=x<=width for x in c["visible"]),"metadata")
            req(all(type(x) is int and x in (0,1,2) for x in st),"status")
            req(all(isinstance(c[k],str) and len(c[k])==64 and all(x in "0123456789abcdef" for x in c[k]) for k in ("reference_sha256","candidate_sha256")),"digest")
            req(type(c["exact_rows"]) is int and 0<=c["exact_rows"]<=n and (c["exact_rows"]==n)==(c["reference_sha256"]==c["candidate_sha256"]),"comparison")
            if c["exact_rows"]!=n or any(x==0 for x in st):fail.append(i)
            if c["prefill"]:seen_prefill+=n
            else:
                req(seen_prefill==0,"decode before prefill");seen_decode+=n
            total+=n;exact+=c["exact_rows"];fast+=st.count(1);fallback+=st.count(2);chunks+=1
            competitive+=sum(v>512 for v in c["visible"])
            if not want["audit"]:history_rows+=n
        req(seen_decode==dec and seen_prefill==len(vs)-dec,"actual selection phase")
    return dict(schema=1,identity=j["identity"],joint_gate=summary,actual_steps=len(steps),actual_chunks=chunks,
        actual_rows=total,exact_rows=exact,fast_rows=fast,fallback_rows=fallback,history_rows=history_rows,competitive_rows=competitive,
        failures=fail,gate_pass=summary["gate_pass"] and not fail,
        limitations=["actual pinned metadata, fused prepare and fixed-2 attention with synthetic projected inputs; not full checkpoint",
            "history fixture splits selector calls only at 258 rows; runtime max step remains 258",
            "same-score reference and host audit synchronizations; not a serving timing test",
            "strict CUDA assertion invalidates context for unsupported domain"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path);a=p.parse_args();d=validate(a.directory);raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    if a.output:
        with a.output.open("xb") as f:f.write(raw)
    else:print(raw.decode())
    sys.exit(0 if d["gate_pass"] else 2)
