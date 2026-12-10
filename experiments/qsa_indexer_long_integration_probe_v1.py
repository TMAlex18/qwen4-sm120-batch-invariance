"""Long-context QSA fused-prepare + canonical selection + fixed-2 attention gate.

Uses actual pinned QSAIndexerMetadataBuilder and QSAIndexer.forward with
synthetic projected inputs. Distinct raw ring and paged compressed/main
tables; no changes to installed source or full-model capability flags.
"""
import hashlib, importlib.util, json, math, sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from vllm import envs
from vllm.models.qwen4_exp.common import qsa_indexer as meta
from vllm.models.qwen4_exp.nvidia import qsa_indexer as layer
from vllm.models.qwen4_exp.nvidia.ops import qsa_prepare as prepare, qsa_indexer as selection, qsa as original
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec, SparseCacheRole

dest, helper_path, attention_path = map(Path,sys.argv[1:4])
assert not dest.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={m.__name__:sha(m.__file__) for m in (meta,layer,prepare,selection,original)}
assert sources=={
    meta.__name__:"24bbe175c54f74f71f11017d7cc945c000c5631888f8d1b07f9ff6cc34dabf66",
    layer.__name__:"36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202",
    prepare.__name__:"afcb0f24173a1ecf376a5a7fd492064d958e63671aec37ca1e378694438e6dd7",
    selection.__name__:"797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6",
    original.__name__:"afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4",
}
HELPER_SHA="416195a87cfedb644a31287c77e20473c174ffffb01038e4f1757166274b6415"
ATTN_SHA="777c56279906b2ccdb4a2d699fa48fef432f4685c7651b1d7103168be4f01bef"
assert sha(helper_path)==HELPER_SHA and sha(attention_path)==ATTN_SHA
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m
helper=load("qsa_long_canonical",helper_path)
attention=load("qsa_long_fixed2",attention_path)
assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.mem_get_info()[0]>8*2**30
torch.cuda.set_per_process_memory_fraction(.09)
torch.manual_seed(20261212)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision("highest")
D="cuda";T=torch.bfloat16;F=torch.float8_e4m3fn
PAGE=1088;R=4;CP=272;HQ=4;HD=128;MH=16;MK=2;MD=256;TOPK=512
LENS=[1,1,65,129];PRIOR=[1088,2051,2112,16255]
TOTAL=[p+n for p,n in zip(PRIOR,LENS)]
NPAGES=[math.ceil(n/PAGE) for n in TOTAL]
CAP=1024;MAX_CONTEXT=16384;POOL=2*sum(NPAGES)+1;RAW_POOL=9
CONDITIONS=["batch","repeat","reordered","relocated","padded_width","head_major","companions_changed"]
old_topk=selection._topk;old_prepare=layer.qsa_prepare
old_budget=envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB;old_bi=envs.VLLM_BATCH_INVARIANT
envs.VLLM_BATCH_INVARIANT=True
envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=8
doc=dict(scope="actual QSA metadata/fused indexer forward, canonical selection and fixed-2 sparse attention; synthetic projected inputs",
         device=torch.cuda.get_device_name(),capability=[12,0],seed=20261212,sources=sources,
         probe_sha256=sha(__file__),helper_sha256=HELPER_SHA,attention_sha256=ATTN_SHA,
         geometry=dict(page=PAGE,compressed_page=CP,ratio=R,raw_ring=R,index_heads=HQ,index_dim=HD,
                       main_heads=MH,main_kv_heads=MK,main_dim=MD,topk=TOPK,max_context=MAX_CONTEXT,max_step=CAP),
         lengths=LENS,prior=PRIOR,totals=TOTAL,pages=NPAGES,rows=[],partitions=[],history_partitions=[],
         reference=[],pass_gate=False)
def save():
    p=dest.with_suffix(".tmp");p.write_text(json.dumps(doc,indent=2,allow_nan=False));p.replace(dest)
def rand(shape,scale=.3):
    return (torch.randn(shape,device=D,dtype=torch.float32)*scale).to(T)
def ix(x,dtype=torch.int32):return torch.tensor(x,device=D,dtype=dtype)
def cu_for(lens):
    out=[0]
    for n in lens:out.append(out[-1]+n)
    return out
def bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and bool(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
def finite(t):return bool(torch.isfinite(t.float()).all())
def fp8cat(ts):return torch.cat([t.view(torch.uint8) for t in ts]).view(F)
def fixture(n):return rand((n,(HQ+1)*HD)),rand((n,2*(MH+MK)*MD))
def take(item,start,n):return tuple(x[start:start+n] for x in item)
config=NS(scheduler_config=NS(max_num_batched_tokens=CAP,max_num_seqs=4),
          parallel_config=NS(decode_context_parallel_size=1),speculative_config=None,num_speculative_tokens=0)
raw_spec=AttentionSpec(block_size=R,num_kv_heads=1,head_size=HD+12,head_size_v=0,dtype=T)
comp_spec=MLAAttentionSpec(block_size=PAGE,num_kv_heads=1,head_size=HD,dtype=F,tokens_per_state=R,cache_role=SparseCacheRole.INDEXER)
freq=1./(10000000.**(torch.arange(0,64,2,device=D,dtype=torch.float32)/64))
angles=torch.arange(MAX_CONTEXT,device=D,dtype=torch.float32)[:,None]*freq[None,:]
rope=NS(cos_sin_cache=torch.cat([angles.cos(),angles.sin()],dim=-1).contiguous().to(T),mrope_section=(11,11,10))
qw,kw,mqw,mkw=(rand((n,),.03) for n in (HD,HD,MD,MD))
attn=NS(use_fused_qsa_prepare=True,kv_cache_dtype="bfloat16",
        q_norm=NS(weight=mqw,variance_epsilon=1e-6),k_norm=NS(weight=mkw),
        _k_scale_float=1.,_v_scale_float=1.)
seen_q=[];observations=[];observe=False
def observed_prepare(*a,**kw):
    seen_q.append(a[7])
    return old_prepare(*a,**kw)
def canonical(logits,visible,token_topk,ratio,indices,workspace,backend,prefill):
    assert token_topk==TOPK*R and ratio==R and backend=="auto"
    helper.canonical_qsa_topk(logits,visible,indices,TOPK)
    if not observe:return
    v=visible.cpu().tolist();scores=logits.cpu().numpy();ids=indices.cpu().numpy()
    for n,score,actual in zip(v,scores,ids):
        assert 0<=n<=len(score)
        score=score[:n];k=min(n,TOPK)
        valid=bool(np.isfinite(score).all())
        expect=np.sort(np.lexsort((np.arange(n,dtype=np.int64),-score))[:k])
        exact=valid and np.array_equal(actual[:k],expect) and bool((actual[k:]==-1).all())
        tie=False
        if n>TOPK:
            ranking=np.sort(score)
            tie=bool(ranking[-TOPK]==ranking[-TOPK-1])
        observations.append((bool(exact),n>TOPK,tie))
layer.qsa_prepare=observed_prepare
selection._topk=canonical
def alloc(head_major=False):
    raw=torch.zeros((RAW_POOL,R,1,HD+12),dtype=T,device=D)
    comp=torch.zeros((POOL,CP,1,HD),dtype=F,device=D)
    if head_major:main=torch.zeros((POOL,MK,PAGE,2*MD),dtype=T,device=D)
    else:main=torch.zeros((POOL,PAGE,MK,2*MD),dtype=T,device=D).transpose(1,2)
    return raw,comp,main
def builders():
    return (meta.QSAIndexerMetadataBuilder(raw_spec,["raw"],config,torch.device(D)),
            meta.QSAIndexerMetadataBuilder(comp_spec,["compressed"],config,torch.device(D)))
def table_for(pages,prior,lens,padded):
    used=[p[:math.ceil((a+n)/PAGE)] for p,a,n in zip(pages,prior,lens)]
    width=max(map(len,used))+(2 if padded else 0)
    assert width<=18
    return used,ix([p+[0]*(width-len(p)) for p in used])
def make_md(b,lens,prior,rings,pages,padded):
    cu=torch.tensor(cu_for(lens),dtype=torch.int32)
    seq=torch.tensor([p+n for p,n in zip(prior,lens)],dtype=torch.int32)
    pos=[i for p,n in zip(prior,lens) for i in range(p,p+n)]
    phys=[ps[i//PAGE]*PAGE+i%PAGE for ps,p,n in zip(pages,prior,lens) for i in range(p,p+n)]
    used,table=table_for(pages,prior,lens,padded)
    raw=b.is_circular_buffer
    raw_phys=[s*R+i%R for s,p,n in zip(rings,prior,lens) for i in range(p,p+n)]
    common=CommonAttentionMetadata(query_start_loc=cu.cuda(),query_start_loc_cpu=cu,
        seq_lens=seq.cuda(),num_reqs=len(lens),num_actual_tokens=sum(lens),max_query_len=max(lens),max_seq_len=int(seq.max()),
        block_table_tensor=ix(rings).view(-1,1) if raw else table,slot_mapping=ix(raw_phys if raw else phys,torch.int64),
        is_prefilling=torch.tensor([n>1 or p==0 for n,p in zip(lens,prior)],dtype=torch.bool),seq_lens_cpu_upper_bound=seq)
    md=b.build(0,common)
    assert md.logical_positions.cpu().tolist()==pos
    assert md.token_to_req.cpu().tolist()==[j for j,n in enumerate(lens) for _ in range(n)]
    assert md.visible_blocks.cpu().tolist()==[(i+1)//b.compress_ratio for i in pos]
    expected=[]
    for n,p,s,ps in zip(lens,prior,rings,pages):
        for j in range(n):
            at=p+j
            if raw:expected.append(s*R+at%R if j>=n-R else -1)
            else:expected.append(ps[at//PAGE]*CP+(at%PAGE)//R if (at+1)%R==0 else -1)
    assert md.slot_mapping.cpu().tolist()==expected
    expected_decodes=sum(n==1 and p>0 for n,p in zip(lens,prior))
    assert md.num_decodes==md.num_decode_tokens==expected_decodes and md.num_prefills==len(lens)-expected_decodes
    if not raw:
        want=[(j,k) for j,(p,n) in enumerate(zip(prior,lens)) for k in range(max(1,(p+n)//R-p//R))]
        got=[tuple(x) for x in md.k_work_metadata.cpu().tolist() if x[0]>=0]
        assert got==want,(got,want)
    return md,ix(phys,torch.int64)
def pages_take(t,ids):
    if t.dtype==F:return t.view(torch.uint8)[ids].clone().view(F)
    return t[ids].clone()
def snapshot(pool,s,ids):
    raw,comp,main=pool
    return dict(raw=raw[s].clone(),compressed=pages_take(comp,ids),main_kv=pages_take(main,ids))
def restore(pool,s,ids,snap):
    raw,comp,main=pool
    raw[s].copy_(snap["raw"])
    comp.view(torch.uint8)[ids]=snap["compressed"].view(torch.uint8)
    main[ids]=snap["main_kv"]
def check_unchanged(before,pool,rings,pages,prior,lens):
    br,bc,bm=before;raw,comp,main=pool
    rr=br.clone();cc=bc.clone();mm=bm.clone()
    # Replace only legal write slots with their post-call values; all other
    # physical bytes (including padding/null/other requests) must match.
    for ring,ps,p,n in zip(rings,pages,prior,lens):
        for at in range(p+max(0,n-R),p+n):
            rr[ring,at%R].copy_(raw[ring,at%R])
        for at in range(p,p+n):
            page=ps[at//PAGE];offset=at%PAGE
            if (at+1)%R==0:cc[page,offset//R].copy_(comp.view(torch.uint8)[page,offset//R])
        # Vector slices across page boundaries preserve the physical strides.
        a=p
        while a<p+n:
            j=a//PAGE;lo=a%PAGE;b=min(p+n,(j+1)*PAGE)
            mm[ps[j],:,lo:lo+b-a].copy_(main[ps[j],:,lo:lo+b-a])
            a=b
    return bits(rr,raw) and bits(cc,comp.view(torch.uint8)) and bits(mm,main)
def step(pool,b,items,prior,rings,pages,*,padded=False,audit=True,attend=True):
    global observe
    raw,comp,main=pool;rb,cb=b;lens=[x[0].shape[0] for x in items];cu=cu_for(lens)
    assert sum(lens)<=CAP and all(p+n<=MAX_CONTEXT for p,n in zip(prior,lens))
    rm,_=make_md(rb,lens,prior,rings,pages,padded);cm,phys=make_md(cb,lens,prior,rings,pages,padded)
    before=(raw.clone(),comp.view(torch.uint8).clone(),main.clone()) if audit else None
    pos=ix([j for n,p in zip(lens,prior) for j in range(p,p+n)],torch.int64).expand(3,-1).contiguous()
    owner=NS(_metadata=lambda:(rm,cm),skip_topk=False,block_topk=TOPK,index_n_heads=HQ,index_kv_heads=1,index_head_dim=HD,
        indexer_dtype=F,token_topk=TOPK*R,compress_ratio=R,topk_backend="auto",rotary_emb=rope,
        q_layernorm=NS(weight=qw,variance_epsilon=1e-6),k_layernorm=NS(weight=kw),
        raw_key_cache=NS(kv_cache=raw,rope_position_offset=HD,rope_position_cache=raw[...,HD:].view(torch.int64)),
        compressed_key_cache=NS(kv_cache=comp))
    qk=torch.cat([t[0] for t in items]).contiguous();qkv=torch.cat([t[1] for t in items]).contiguous()
    seen_q.clear();observations.clear();observe=audit
    try:
        out,main_out=layer.QSAIndexer.forward(owner,qk,pos,attn=attn,qkv=qkv,slot_mapping=phys,main_kv_cache=main)
    finally:observe=False
    assert len(seen_q)==1 and main_out is not None
    idxq=seen_q.pop()
    if not audit and not attend:return None,True
    assert len(observations)==sum(lens)
    q,g=main_out
    if attend:
        k,v=main.transpose(1,2).split(MD,dim=-1)
        att_out=torch.empty_like(q)
        n=cm.num_decode_tokens
        for a,z,prefill in ((0,n,False),(n,len(q),True)):
            if z>a:
                attention.qsa_sparse_paged_attention(q[a:z],k,v,out[a:z],cm.block_table,cm.token_to_req[a:z],
                    prefill,out=att_out[a:z],output_gate=g[a:z],positions=cm.logical_positions[a:z],
                    compress_ratio=R,bi_fixed_split=True)
        torch.cuda.synchronize()
        assert finite(att_out)
    else:att_out=None
    untouched=check_unchanged(before,pool,rings,pages,prior,lens)
    outputs=[]
    for j,(n,p,s,ps) in enumerate(zip(lens,prior,rings,pages)):
        a,z=cu[j:j+2];observed=observations[a:z]
        result=dict(index_q=idxq[a:z].clone(),main_q=q[a:z].clone(),gate=g[a:z].clone(),selected=out[a:z].clone(),
            **snapshot(pool,s,ps),canonical=all(o[0] for o in observed),competitive_rows=sum(o[1] for o in observed),
            tie_rows=sum(o[2] for o in observed))
        if attend:result["attention"]=att_out[a:z].clone()
        outputs.append(result)
    return outputs,untouched
def history(item,n,pages_count,chunk=CAP):
    p=alloc();b=builders();ids=list(range(1,pages_count+1));s=0
    while s<n:
        size=min(chunk,n-s)
        step(p,b,[take(item,s,size)],[s],[1],[ids],audit=False,attend=False)
        s+=size
    return snapshot(p,1,ids)
def placements(order,relocate=False):
    p=1;tables=[]
    for i in order:
        n=NPAGES[i]
        tables.append(list(range(POOL-p,POOL-p-n,-1)) if relocate else list(range(p,p+n)))
        p+=n
    rings=list(range(8,8-len(order),-1)) if relocate else list(range(1,len(order)+1))
    return rings,tables
def run(order,cond,histories):
    p=alloc(cond=="head_major");b=builders()
    rings,pages=placements(order,cond=="relocated")
    items=[]
    for j,(i,s,ps) in enumerate(zip(order,rings,pages)):
        restore(p,s,ps,histories[i])
        it=take(data[i],PRIOR[i],LENS[i])
        if cond=="companions_changed" and j!=0:it=tuple(-x for x in it)
        items.append(it)
    return step(p,b,items,[PRIOR[i] for i in order],rings,pages,padded=cond=="padded_width")
FIELDS=("index_q","main_q","gate","selected","raw","compressed","main_kv","attention")
def checks(a,b):return {k:bits(a[k],b[k]) for k in FIELDS}
def compare(a,b):
    return dict(checks=checks(a,b),canonical=a["canonical"] and b["canonical"],
                competitive_rows=a["competitive_rows"],tie_rows=a["tie_rows"])
def reference(i,a):
    # Logical K/V assembled only from the request-owned pages. Sample the
    # first and last active queries, including the competitive long row.
    cache=a["main_kv"].transpose(1,2).reshape(-1,MK,2*MD)
    samples=[]
    for j in sorted(set((0,LENS[i]-1))):
        pos=PRIOR[i]+j;groups=[x for x in a["selected"][j].cpu().tolist() if x>=0]
        logical=[x*R+t for x in groups for t in range(R)]+list(range(((pos+1)//R)*R,pos+1))
        kv=cache[ix(logical,torch.int64)].float()
        k,v=kv.split(MD,dim=-1);k=k.repeat_interleave(MH//MK,dim=1);v=v.repeat_interleave(MH//MK,dim=1)
        q=a["main_q"][j].float()
        expected=torch.einsum("hs,shd->hd",(torch.einsum("hd,shd->hs",q,k)/math.sqrt(MD)).softmax(-1),v)*a["gate"][j].float().sigmoid()
        delta=a["attention"][j].float()-expected
        samples.append(dict(request=i,query=j,position=pos,selected_tokens=len(logical),
            rel_l2=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(expected).clamp_min(1e-12)),
            max_abs=float(delta.abs().max())))
    return samples
def partition(i,parts,history_snap):
    p=alloc();b=builders();ids=list(range(1,NPAGES[i]+1));restore(p,1,ids,history_snap)
    s=PRIOR[i];out=[]
    for n in parts:
        r,ok=step(p,b,[take(data[i],s,n)],[s],[1],[ids]);assert ok
        out.append(r[0]);s+=n
    assert s==TOTAL[i]
    final=dict(out[-1])
    for k in ("index_q","main_q","gate","selected","attention"):
        final[k]=fp8cat([x[k] for x in out]) if k=="index_q" else torch.cat([x[k] for x in out])
    final["canonical"]=all(r["canonical"] for r in out)
    final["competitive_rows"]=sum(r["competitive_rows"] for r in out)
    final["tie_rows"]=sum(r["tie_rows"] for r in out)
    return final
def good(row):
    return row["slots_untouched"] and row["canonical"] and all(row["checks"].values())
save()
try:
    with torch.inference_mode():
        data=[fixture(n) for n in TOTAL]
        histories={}
        for i in range(4):
            histories[i]=history(data[i],PRIOR[i],NPAGES[i])
            print("LONG_HISTORY_READY",i,PRIOR[i],NPAGES[i],flush=True)
        single={}
        for i in range(4):
            a,ok=run([i],"batch",histories);assert ok
            single[i]=a[0];doc["reference"].extend(reference(i,a[0]))
        for group,base in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
            for cond in CONDITIONS:
                order=([1,0,3,2] if group=="mixed" else base[::-1]) if cond=="reordered" else base[:]
                out,ok=run(order,cond,histories)
                for j,(i,a) in enumerate(zip(order,out)):
                    if cond=="companions_changed" and j:continue
                    doc["rows"].append(dict(group=group,condition=cond,request=i,slots_untouched=ok,**compare(a,single[i])))
                save()
            print("LONG_GROUP_DONE",group,len(doc["rows"]),sum(good(r) for r in doc["rows"]),flush=True)
        for i,parts in ((2,[64,1]),(2,[63,2]),(3,[64,65]),(3,[63,66]),(3,[128,1])):
            a=partition(i,parts,histories[i])
            doc["partitions"].append(dict(request=i,parts=parts,slots_untouched=True,**compare(a,single[i])))
            save()
        for i,chunk in ((1,511),(2,511),(3,511)):
            alt=history(data[i],PRIOR[i],NPAGES[i],chunk)
            state_checks={k:bits(alt[k],histories[i][k]) for k in alt}
            a,ok=run([i],"batch",{i:alt})
            doc["history_partitions"].append(dict(request=i,history_chunk=chunk,baseline_chunk=CAP,
                history_checks=state_checks,slots_untouched=ok,**compare(a[0],single[i])))
            save()
        doc["pass_gate"]=(len(doc["rows"])==51 and len(doc["partitions"])==5 and len(doc["history_partitions"])==3
            and all(good(r) for r in doc["rows"]+doc["partitions"]+doc["history_partitions"])
            and all(all(r["history_checks"].values()) for r in doc["history_partitions"])
            and all(r["rel_l2"]<=.015 for r in doc["reference"]))
except Exception as exc:
    doc["error"]=type(exc).__name__+": "+str(exc)
    raise
finally:
    layer.qsa_prepare=old_prepare
    selection._topk=old_topk
    envs.VLLM_BATCH_INVARIANT=old_bi
    envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=old_budget
    save()
print("LONG_INTEGRATION_GATE",len(doc["rows"]),len(doc["partitions"]),len(doc["history_partitions"]),doc["pass_gate"],flush=True)

