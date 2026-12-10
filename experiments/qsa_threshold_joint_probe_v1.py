"""Actual fused prepare/indexer/attention gate with strict GPU threshold recovery."""
import hashlib,sys
from pathlib import Path
SELF=Path(__file__).resolve()
PARENT=SELF.with_name("qsa_indexer_long_integration_probe_v1.py")
PARENT_SHA="d897095b14e37c8f18018ba97d32b00dc2a8652b82ad74bed1350c48582d79ba"
SAFE_SHA="a39429d1d0ab3909054378429fd3f3df44e2caf41e7c887931891a6d431e838b"
PRIOR_SHA="020f0b2f1f5491a471fa792b787aab967285544437d476fd50af0e4052d62dfb"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(s):
    changes=[
        ('attention=load("qsa_long_fixed2",attention_path)','''attention=load("qsa_long_fixed2",attention_path)
safe_path=Path(sys.argv[4]);assert sha(safe_path)==SAFE_SHA
safe=load("qsa_threshold_strict_joint",safe_path)'''),
        ('def save():','doc.update(status="running",threshold_worker_sha256=WORKER_SHA,safe_sha256=SAFE_SHA,step_audits=[])\ndef save():'),
        ('seen_q=[];observations=[];observe=False','seen_q=[];observations=[];observe=False;step_audit=None'),
        ('    helper.canonical_qsa_topk(logits,visible,indices,TOPK)','''    assert step_audit is not None
    assert logits.is_contiguous() and visible.is_contiguous() and indices.is_contiguous()
    expected=torch.empty_like(indices)
    helper.canonical_qsa_topk(logits,visible,expected,TOPK)
    # Keep the historical 1024/511-token history partition fixtures intact.
    # Split only selection, with no scorer or prepare/cache changes.
    for lo in range(0,logits.shape[0],258):
        hi=min(lo+258,logits.shape[0]);x=logits[lo:hi];v=visible[lo:hi];y=indices[lo:hi];e=expected[lo:hi]
        status=safe.strict_select(x,v,y)
        torch.cuda.synchronize()
        st=status.cpu().tolist();vs=v.cpu().tolist()
        exact=int((y==e).all(-1).sum().item())
        def digest(z):return hashlib.sha256(z.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
        step_audit["chunks"].append(dict(rows=hi-lo,width=logits.shape[1],prefill=prefill,
            visible=vs,status=st,exact_rows=exact,reference_sha256=digest(e),candidate_sha256=digest(y)))
        assert exact==hi-lo and all(z in (1,2) for z in st),"strict threshold parity"
    assert bits(indices,expected)'''),
        ('    global observe\n    raw,comp,main=pool;','    global observe,step_audit\n    raw,comp,main=pool;'),
        ('    seen_q.clear();observations.clear();observe=audit','''    seen_q.clear();observations.clear();observe=audit
    assert step_audit is None
    step_audit=dict(lens=lens,prior=prior,padded=padded,audit=audit,attend=attend,chunks=[])
    doc["step_audits"].append(step_audit)'''),
        ('    finally:observe=False\n    assert len(seen_q)==1','''    finally:observe=False
    assert sum(x["rows"] for x in step_audit["chunks"])==sum(lens)
    assert [v for x in step_audit["chunks"] for v in x["visible"]]==[(i+1)//R for p,n in zip(prior,lens) for i in range(p,p+n)]
    step_audit=None
    assert len(seen_q)==1'''),
        ('scope="actual QSA metadata/fused indexer forward, canonical selection and fixed-2 sparse attention; synthetic projected inputs"','scope="actual QSA metadata/fused indexer forward, strict threshold selection and fixed-2 sparse attention; synthetic projected inputs"'),
        ('            and all(r["rel_l2"]<=.015 for r in doc["reference"]))','            and all(r["rel_l2"]<=.015 for r in doc["reference"]))\n        doc["status"]="completed"'),
        ('    doc["error"]=type(exc).__name__+": "+str(exc)','    doc["status"]="error";doc["error"]=type(exc).__name__+": "+str(exc)')
    ]
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def main():
    assert len(sys.argv)==5 and sha(PARENT)==PARENT_SHA
    assert sha(Path("/content/qwen4-tools/baseline/qsa-threshold-safe-probe-v1/report.json"))==PRIOR_SHA
    s=transform(PARENT.read_text(encoding="utf8"))
    exec(compile(s,str(PARENT),"exec"),dict(__name__="__main__",__file__=str(PARENT),WORKER_SHA=sha(SELF),SAFE_SHA=SAFE_SHA))
if __name__=="__main__":main()
