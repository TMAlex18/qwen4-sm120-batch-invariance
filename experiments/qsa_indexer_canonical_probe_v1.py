"""SM120 QSA indexer competitive top-k and multi-page selection audit.

Synthetic FP8 Q/K at checkpoint geometry. Real installed paged score kernels
and persistent top-k dispatch, with valid-logit capture. This does not exercise
fused prepare, actual checkpoint activations, or long-context model forward.
"""
import hashlib
import importlib.util
import numpy as np
import json
import math
import sys
from pathlib import Path
import torch
from vllm import envs
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops

dest=Path(sys.argv[1])
assert not dest.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SOURCE="797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6"
assert sha(ops.__file__)==SOURCE
assert torch.cuda.get_device_capability()==(12,0)
assert torch.cuda.mem_get_info()[0]>4*2**30
torch.cuda.set_per_process_memory_fraction(.035)
torch.manual_seed(20261211)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision("highest")
D="cuda";F=torch.float8_e4m3fn
PAGE=272;R=4;HQ=4;HD=128;TOPK=512
FIXTURES=[
    ("page_boundary",[1087,1088,1089,2052],False),
    ("budget_boundary",[2047,2048,2052,4097],False),
    ("competitive",[2052,4097,8193,16384],False),
    ("ties",[2052,4097,8193,16384],True),
]
ROWS=[5,17,33,65]
CONDITIONS=["batch","repeat","reverse","relocated","padded_width",
            "small_workspace","changed_companions","duplicate_target"]
installed_topk=ops._topk
helper_path=Path(sys.argv[2])
assert sha(helper_path)=="416195a87cfedb644a31287c77e20473c174ffffb01038e4f1757166274b6415"
spec=importlib.util.spec_from_file_location("qwen4_bi_qsa_topk",helper_path)
candidate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
def old_topk(logits,visible,token_topk,ratio,indices,workspace,backend,prefill):
    assert token_topk==2048 and ratio==4 and backend=="auto"
    candidate.canonical_qsa_topk(logits,visible,indices,512)

old_budget=envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
doc=dict(scope="synthetic FP8 paged indexer logits and canonical stable top-k; non-spec Eager; no fused prepare",
         helper_sha256=sha(helper_path),
         probe_sha256=sha(__file__),source_sha256=SOURCE,device=torch.cuda.get_device_name(),capability=[12,0],
         seed=20261211,geometry=dict(page=PAGE,compression=R,heads=HQ,dim=HD,topk=TOPK),
         query_rows=ROWS,original_workspace_mb=old_budget,fixtures=[],pass_gate=False)
def save():
    p=dest.with_suffix(".tmp")
    p.write_text(json.dumps(doc,indent=2,allow_nan=False))
    p.replace(dest)
def ix(x,dtype=torch.int32):return torch.tensor(x,dtype=dtype,device=D)
def rand(shape):
    return (torch.randn(shape,dtype=torch.float32,device=D)*.5).to(F)
def fp8cat(xs):
    return torch.cat([x.view(torch.uint8) for x in xs]).view(F)
def bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
def qtake(t,idx):
    return t.view(torch.uint8)[idx].view(F)
def mkfixture(name,lengths,ties):
    keys=[];queries=[];visible=[]
    for i,n in enumerate(lengths):
        groups=n//R
        if ties:
            prototypes=rand((16,HD))
            k=qtake(prototypes,torch.arange(groups,device=D)%16)
        else:k=rand((groups,HD))
        q=rand((ROWS[i],HQ,HD))
        if ties:
            # Exact boundary ties from repeated keys, plus a zero-query row.
            q.view(torch.uint8)[0].zero_()
        keys.append(k);queries.append(q)
        visible.append([(j+1)//R for j in range(n-ROWS[i],n)])
    needed=[math.ceil(k.shape[0]/PAGE) for k in keys]
    count=sum(needed)
    a=[];b=[];p=1
    for n in needed:
        a.append(list(range(p,p+n)))
        b.append(list(range(2*count+1-p,2*count+1-p-n,-1)))
        p+=n
    assert len({j for row in a+b for j in row})==2*count
    def storage(layout,alter=False):
        cache=torch.zeros((2*count+1,PAGE,1,HD),dtype=F,device=D)
        for i,(k,table) in enumerate(zip(keys,layout)):
            values=(-k.float()).to(F) if alter and i!=0 else k
            for j,s in enumerate(table):
                chunk=values[j*PAGE:(j+1)*PAGE]
                cache[s,:len(chunk),0].view(torch.uint8).copy_(chunk.view(torch.uint8))
        return cache
    stores={"a":storage(a),"b":storage(b),"alter":storage(a,True)}
    return dict(name=name,lengths=lengths,ties=ties,keys=keys,queries=queries,visible=visible,
                layout_a=a,layout_b=b,stores=stores,max_pages=max(needed))
def check_selection(score,idx):
    n=score.numel();k=min(n,TOPK)
    selected=idx[:k];tail=idx[k:]
    valid=(selected.numel()==k and bool((tail==-1).all()) and bool(((selected>=0)&(selected<n)).all())
           and selected.unique().numel()==k and bool(torch.isfinite(score).all()))
    if not valid:return dict(valid=False,optimal=False,boundary_tie=False,canonical=False)
    # Independent CPU lexicographic oracle, not the GPU stable-sort helper.
    scores=score.numpy()
    expected=np.sort(np.lexsort((np.arange(n,dtype=np.int64),-scores))[:k])
    canonical=bool(np.array_equal(selected.numpy(),expected))
    if n<=TOPK:return dict(valid=True,optimal=True,boundary_tie=False,canonical=canonical)
    chosen=torch.zeros(n,dtype=torch.bool);chosen[selected.long()]=True
    low=float(score[chosen].min());high=float(score[~chosen].max())
    return dict(valid=True,optimal=low>=high,boundary_tie=low==high,canonical=canonical)
def run(f,order,mode,condition="reference",capture=True):
    layout=f["layout_b"] if condition=="relocated" else f["layout_a"]
    store=f["stores"]["b" if condition=="relocated" else "alter" if condition=="changed_companions" else "a"]
    qs=[];vs=[];sizes=[];tables=[]
    for i in order:
        q=f["queries"][i] if mode=="prefill" else f["queries"][i][-1:]
        if condition=="changed_companions" and i!=0:q=(-q.float()).to(F)
        v=f["visible"][i] if mode=="prefill" else f["visible"][i][-1:]
        qs.append(q);vs.extend(v);sizes.append(len(v));tables.append(layout[i])
    width=max(map(len,tables))
    if condition=="padded_width":width=f["max_pages"]+2
    table=ix([t+[0]*(width-len(t)) for t in tables])
    q=fp8cat(qs).contiguous();visible=ix(vs)
    out=torch.full((len(q),TOPK),-999,dtype=torch.int32,device=D)
    cu=[0]
    for n in sizes:cu.append(cu[-1]+n)
    captured=[];widths=[]
    def observed(logits,visible_blocks,token_topk,compress_ratio,block_indices,workspace,backend,prefill):
        # Preserve the real selection call; clone its valid score inputs
        # before the call in case an implementation reuses the workspace.
        saved=logits.detach().clone()
        old_topk(logits,visible_blocks,token_topk,compress_ratio,block_indices,workspace,backend,prefill)
        v=visible_blocks.cpu().tolist();scores=saved.cpu()
        captured.extend(scores[j,:n].clone() for j,n in enumerate(v))
        widths.append(int(logits.shape[1]))
    envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1 if condition=="small_workspace" else 8
    ops._topk=observed if capture else old_topk
    try:
        if mode=="prefill":
            ops.qsa_select_paged_prefill(q,store,table,ix(cu),visible,TOPK*R,R,max(sizes),out,max(f["lengths"][i] for i in order),"auto")
        else:
            ops.qsa_select_paged_decode(q,store,table,visible,TOPK*R,R,1,out,"auto")
        torch.cuda.synchronize()
        ids=out.cpu()
    finally:
        ops._topk=installed_topk
        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=old_budget
    if not capture:return ids
    assert len(captured)==len(vs) and all(s.numel()==n for s,n in zip(captured,vs))
    res=[]
    for i,(lo,hi) in enumerate(zip(cu,cu[1:])):
        scores=captured[lo:hi];idx=ids[lo:hi].clone()
        checks=[check_selection(s,x) for s,x in zip(scores,idx)]
        res.append(dict(scores=scores,ids=idx,valid=all(z["valid"] for z in checks),
                        optimal=all(z["optimal"] for z in checks),
                        ties=sum(z["boundary_tie"] for z in checks),canonical=all(z["canonical"] for z in checks)))
    return res,widths
def compare(a,b):
    assert len(a["scores"])==len(b["scores"])
    same_scores=[bits(x,y) for x,y in zip(a["scores"],b["scores"])]
    diffs=[float((x-y).abs().max()) if x.numel() else 0.0 for x,y in zip(a["scores"],b["scores"])]
    sa=a["ids"];sb=b["ids"]
    same_ids=(sa==sb).all(-1)
    same_set=(sa.sort(-1).values==sb.sort(-1).values).all(-1)
    return dict(rows=len(same_scores),score_exact_rows=sum(same_scores),
                ordered_exact_rows=int(same_ids.sum()),set_exact_rows=int(same_set.sum()),
                max_score_abs=max(diffs),valid=a["valid"] and b["valid"],optimal=a["optimal"] and b["optimal"],
                boundary_tie_rows=b["ties"],canonical=a["canonical"] and b["canonical"])
def last(x):
    score=x["scores"][-1];ids=x["ids"][-1:]
    c=check_selection(score,ids[0])
    return dict(scores=[score],ids=ids,valid=c["valid"],optimal=c["optimal"],ties=int(c["boundary_tie"]),canonical=c["canonical"])
def reference(f,i,mode,actual):
    sample=[0,len(actual["scores"])//2,len(actual["scores"])-1] if mode=="prefill" else [0]
    rows=[]
    for j in sorted(set(sample)):
        qidx=j if mode=="prefill" else ROWS[i]-1
        score=actual["scores"][j];n=score.numel()
        q=f["queries"][i][qidx].float().cpu().double()
        k=f["keys"][i][:n].float().cpu().double()
        expected=(k@q.T).clamp_min(0).sum(-1)
        delta=score.double()-expected
        rows.append(dict(request=i,mode=mode,query_index=qidx,visible_groups=n,
                         max_abs=float(delta.abs().max()),
                         rel_l2=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(expected).clamp_min(1e-12))))
    return rows
def verdict(rows,ref,cross,controls):
    selection=all(r["valid"] and r["optimal"] and r["canonical"] and r["ordered_exact_rows"]==r["rows"]
                  for r in rows+cross)
    scores=all(r["score_exact_rows"]==r["rows"] for r in rows+cross)
    accuracy=all(r["rel_l2"]<=.0005 for r in ref)
    return dict(selection_gate=selection,score_gate=scores,reference_gate=accuracy,
                observation_gate=all(controls),strict_gate=selection and scores and accuracy and all(controls))
save()
try:
    with torch.inference_mode():
        for name,lengths,ties in FIXTURES:
            f=mkfixture(name,lengths,ties)
            group=dict(name=name,lengths=lengths,ties=ties,rows=[],reference=[],cross_mode=[],observation_controls=[])
            refs={};batches={}
            for mode in ("prefill","decode"):
                refs[mode]={}
                for i in range(4):
                    a,w=run(f,[i],mode)
                    refs[mode][i]=a[0]
                    group["reference"].extend(reference(f,i,mode,a[0]))
                for condition in CONDITIONS:
                    order=[3,2,1,0] if condition=="reverse" else [0]*4 if condition=="duplicate_target" else [0,1,2,3]
                    actual,widths=run(f,order,mode,condition)
                    if condition=="batch":
                        batches[mode]=actual
                        plain=run(f,order,mode,condition,capture=False)
                        group["observation_controls"].append(bool(bits(plain,torch.cat([a["ids"] for a in actual]))))
                    for j,(i,b) in enumerate(zip(order,actual)):
                        if condition=="changed_companions" and i!=0:continue
                        group["rows"].append(dict(mode=mode,condition=condition,request=i,occurrence=j,
                            score_chunks=len(widths),logits_widths=widths,**compare(refs[mode][i],b)))
            for i in range(4):
                group["cross_mode"].append(dict(condition="singleton",request=i,**compare(last(refs["prefill"][i]),refs["decode"][i])))
                group["cross_mode"].append(dict(condition="batch",request=i,**compare(last(batches["prefill"][i]),batches["decode"][i])))
            group.update(verdict(group["rows"],group["reference"],group["cross_mode"],group["observation_controls"]))
            doc["fixtures"].append(group);save()
            print("INDEXER_LONG_FIXTURE",name,"selection",group["selection_gate"],"scores",group["score_gate"],
                  "reference",group["reference_gate"],"ordered_fail",sum(r["ordered_exact_rows"]!=r["rows"] for r in group["rows"]+group["cross_mode"]),flush=True)
        doc["pass_gate"]=len(doc["fixtures"])==4 and all(g["strict_gate"] for g in doc["fixtures"])
except Exception as exc:
    doc["error"]=type(exc).__name__+": "+str(exc)
    raise
finally:
    ops._topk=installed_topk
    envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=old_budget
    save()
print("INDEXER_CANONICAL_GATE",doc["pass_gate"],flush=True)
