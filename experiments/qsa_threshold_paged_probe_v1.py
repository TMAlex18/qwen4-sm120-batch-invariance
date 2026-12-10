"""Use the exact original paged scorer audit with the threshold selector under test."""
import hashlib,sys
from pathlib import Path
SELF=Path(__file__).resolve()
PARENT=SELF.with_name("qsa_indexer_canonical_probe_v1.py")
PARENT_SHA="ca560ddb9840d72e1dd44f77b8fa01ac9bab1e7873ac5bb21676c9044bae06a9"
PROBE_SHA="e085aeb436a2d5fa109e0f7be37d16f4ba54dec7109dbb0a449ade003f3a69b2"
BENCH_SHA="5cf04ad5fd3cc57f2dddb5115f4938dfe80e7697f4abc52e582c960640fa129a"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(s):
    changes=[
        ('def old_topk(logits,visible,token_topk,ratio,indices,workspace,backend,prefill):\n    assert token_topk==2048 and ratio==4 and backend=="auto"\n    candidate.canonical_qsa_topk(logits,visible,indices,512)',
         '''threshold_path=Path(sys.argv[3])
assert sha(threshold_path)==THRESHOLD_SHA
threshold_spec=importlib.util.spec_from_file_location("threshold_isolated_paged",threshold_path)
threshold=importlib.util.module_from_spec(threshold_spec);threshold_spec.loader.exec_module(threshold)
active_chunks=None
def digest_tensor(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def reference_topk(logits,visible,token_topk,ratio,indices,workspace,backend,prefill):
    assert token_topk==2048 and ratio==4 and backend=="auto"
    candidate.canonical_qsa_topk(logits,visible,indices,512)
def old_topk(logits,visible,token_topk,ratio,indices,workspace,backend,prefill):
    assert token_topk==2048 and ratio==4 and backend=="auto" and active_chunks is not None
    assert logits.is_contiguous() and visible.is_contiguous() and indices.is_contiguous()
    expected=torch.empty_like(indices)
    reference_topk(logits,visible,token_topk,ratio,expected,workspace,backend,prefill)
    status=threshold.threshold_probe(logits,visible,indices)
    torch.cuda.synchronize()
    vis=visible.cpu().tolist()
    eq=(expected==indices).all(-1)
    ref_sha=digest_tensor(expected);got_sha=digest_tensor(indices)
    status_list=status.cpu().tolist()
    active_chunks.append(dict(rows=logits.shape[0],width=logits.shape[1],prefill=prefill,
        visible=vis,reference_sha256=ref_sha,candidate_sha256=got_sha,
        exact_rows=int(eq.sum().item()),certificates=status_list))
    assert bool(eq.all()) and status_list==[1]*len(vis),"threshold certificate/parity failure"'''),
        ('def save():','doc.update(threshold_worker_sha256=WORKER_SHA,threshold_sha256=THRESHOLD_SHA,status="running",dispatch_runs=[])\ndef save():'),
        ('def run(f,order,mode,condition="reference",capture=True):','''def run(f,order,mode,condition="reference",capture=True):
    global active_chunks
    assert active_chunks is None
    active_chunks=[]
    audit=dict(fixture=f["name"],order=order,mode=mode,condition=condition,
        candidate=capture,chunks=active_chunks)
    doc["dispatch_runs"].append(audit)'''),
        ('    ops._topk=observed if capture else old_topk','    ops._topk=observed if capture else reference_topk'),
        ('        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=old_budget\n    if not capture:return ids','''        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=old_budget
        active_chunks=None
    audit["output_sha256"]=digest_tensor(ids)
    if not capture:return ids'''),
        ('scope="synthetic FP8 paged indexer logits and canonical stable top-k; non-spec Eager; no fused prepare"','scope="actual installed paged FP8 score kernels and threshold candidate; synthetic Q/K; non-spec Eager; no fused prepare"'),
        ('    doc["pass_gate"]=len(doc["fixtures"])==4 and all(g["strict_gate"] for g in doc["fixtures"])','    doc["pass_gate"]=len(doc["fixtures"])==4 and all(g["strict_gate"] for g in doc["fixtures"])\n        doc["status"]="completed"'),
        ('    doc["error"]=type(exc).__name__+": "+str(exc)','    doc["status"]="error";doc["error"]=type(exc).__name__+": "+str(exc)')
    ]
    # Preserve indentation on completion line, which is inside inference_mode.
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def main():
    assert len(sys.argv)==4 and sha(PARENT)==PARENT_SHA
    p=Path("/content/qwen4-tools/baseline/qsa-threshold-benchmark-v1/report.json")
    assert sha(p)==BENCH_SHA
    source=transform(PARENT.read_text(encoding="utf8"))
    exec(compile(source,str(PARENT),"exec"),dict(__name__="__main__",__file__=str(PARENT),WORKER_SHA=sha(SELF),THRESHOLD_SHA=PROBE_SHA))
if __name__=="__main__":main()
