"""Pinned QSA indexer prepare/metadata gate for short-context SM120 BI.

Real fused QSAIndexer.forward, synthetic projected inputs, 1024-token contract.
No claim for competitive top-k (visible blocks > 512) or complete engine.
"""
import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from vllm.models.qwen4_exp.common import qsa_indexer as meta
from vllm.models.qwen4_exp.nvidia import qsa_indexer as layer
from vllm.models.qwen4_exp.nvidia.ops import qsa_prepare as prepare
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as selection
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec,MLAAttentionSpec,SparseCacheRole

dest=Path(sys.argv[1]);assert not dest.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={m.__name__:sha(m.__file__) for m in (meta,layer,prepare,selection)}
assert sources[meta.__name__]=="24bbe175c54f74f71f11017d7cc945c000c5631888f8d1b07f9ff6cc34dabf66"
assert sources[layer.__name__]=="36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202"
assert sources[prepare.__name__]=="afcb0f24173a1ecf376a5a7fd492064d958e63671aec37ca1e378694438e6dd7"
assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.mem_get_info()[0]>4*2**30
torch.cuda.set_per_process_memory_fraction(.04)
torch.manual_seed(20261209);torch.backends.cuda.matmul.allow_tf32=False
D="cuda";T=torch.bfloat16;F=torch.float8_e4m3fn
PAGE=1088;R=4;CPAGE=272;NPOOL=10;HQ=4;HD=128;MH=16;MK=2;MD=256
LENS=[1,1,65,129];PRIOR=[67,63,0,64];SLOTS=[1,3,5,7]
doc=dict(scope="synthetic actual fused QSA indexer forward, metadata, ring/compressed/main KV; short-context only",
    device=torch.cuda.get_device_name(),capability=[12,0],seed=20261209,
    shape=dict(index_heads=HQ,index_dim=HD,main_heads=MH,main_kv_heads=MK,main_dim=MD,ratio=R,raw_ring=R,page=PAGE,budget=2048,max_context=1024),
    sources=sources,probe_sha256=sha(__file__),lengths=LENS,prior=PRIOR,rows=[],partitions=[],pass_gate=False)
def save():
    p=dest.with_suffix(".tmp");p.write_text(json.dumps(doc,indent=2,allow_nan=False));p.replace(dest)
def rand(s,scale=.3):return (torch.randn(s,device=D,dtype=torch.float32)*scale).to(T)
def ix(x,dtype=torch.int32):return torch.tensor(x,device=D,dtype=dtype)
def starts(lens):
    cu=[0]
    for n in lens:cu.append(cu[-1]+n)
    return cu
def bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and bool(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
def fixture(n):return rand((n,(HQ+1)*HD)),rand((n,2*(MH+MK)*MD))
data=[fixture(p+n) for p,n in zip(PRIOR,LENS)]
config=NS(scheduler_config=NS(max_num_batched_tokens=1024,max_num_seqs=8),
          parallel_config=NS(decode_context_parallel_size=1),speculative_config=None,num_speculative_tokens=0)
raw_spec=AttentionSpec(block_size=R,num_kv_heads=1,head_size=HD+12,head_size_v=0,dtype=T)
comp_spec=MLAAttentionSpec(block_size=PAGE,num_kv_heads=1,head_size=HD,dtype=F,
                        tokens_per_state=R,cache_role=SparseCacheRole.INDEXER)
freq=1./(10000000.**(torch.arange(0,64,2,device=D,dtype=torch.float32)/64))
angles=torch.arange(1024,device=D,dtype=torch.float32)[:,None]*freq[None,:]
rope=NS(cos_sin_cache=torch.cat([angles.cos(),angles.sin()],dim=-1).contiguous().to(T),
        mrope_section=(11,11,10))
qw,kw,mqw,mkw=(rand((n,),.03) for n in (HD,HD,MD,MD))
seen_q=[]
old_prepare=layer.qsa_prepare
def observed_prepare(*args,**kwargs):
    seen_q.append(args[7])
    return old_prepare(*args,**kwargs)
layer.qsa_prepare=observed_prepare
attn=NS(use_fused_qsa_prepare=True,kv_cache_dtype="bfloat16",
        q_norm=NS(weight=mqw,variance_epsilon=1e-6),k_norm=NS(weight=mkw),
        _k_scale_float=1.,_v_scale_float=1.)

def pool():
    return (torch.zeros((NPOOL,R,1,HD+12),dtype=T,device=D),
            torch.zeros((NPOOL,CPAGE,1,HD),dtype=F,device=D),
            torch.zeros((NPOOL,MK,PAGE,2*MD),dtype=T,device=D))
def builder_pair():
    return (meta.QSAIndexerMetadataBuilder(raw_spec,["raw"],config,torch.device(D)),
            meta.QSAIndexerMetadataBuilder(comp_spec,["compressed"],config,torch.device(D)))
def make_md(b,lens,prior,slots):
    cu=torch.tensor(starts(lens),dtype=torch.int32);seq=torch.tensor([p+n for p,n in zip(prior,lens)],dtype=torch.int32)
    positions=[i for p,n in zip(prior,lens) for i in range(p,p+n)]
    phys=[s*PAGE+p+i for n,p,s in zip(lens,prior,slots) for i in range(n)]
    m=CommonAttentionMetadata(query_start_loc=cu.cuda(),query_start_loc_cpu=cu,
        seq_lens=seq.cuda(),num_reqs=len(lens),num_actual_tokens=sum(lens),max_query_len=max(lens),max_seq_len=int(seq.max()),
        block_table_tensor=ix(slots).view(-1,1),slot_mapping=ix(phys,torch.int64),
        is_prefilling=torch.tensor([n>1 or p==0 for n,p in zip(lens,prior)],dtype=torch.bool),
        seq_lens_cpu_upper_bound=seq)
    md=b.build(0,m)
    assert md.logical_positions.cpu().tolist()==positions
    assert md.token_to_req.cpu().tolist()==[j for j,n in enumerate(lens) for _ in range(n)]
    assert md.visible_blocks.cpu().tolist()==[(p+1)//b.compress_ratio for p in positions]
    expected=[]
    for n,p,s in zip(lens,prior,slots):
        for j in range(n):
            pos=p+j
            if b.is_circular_buffer:expected.append(s*R+pos%R if j>=n-R else -1)
            else:expected.append(s*CPAGE+pos//R if (pos+1)%R==0 else -1)
    assert md.slot_mapping.cpu().tolist()==expected,(md.slot_mapping.cpu().tolist(),expected)
    if not b.is_circular_buffer:
        want=[(j,k) for j,(p,n) in enumerate(zip(prior,lens)) for k in range(max(1,(p+n)//R-p//R))]
        got=[tuple(x) for x in md.k_work_metadata.cpu().tolist() if x[0]>=0]
        assert got==want,(got,want)
    return md,ix(phys,torch.int64)
def step(p,b,items,prior,slots):
    raw,comp,main=p;rb,cb=b;lens=[x[0].shape[0] for x in items];cu=starts(lens)
    rm,_=make_md(rb,lens,prior,slots);cm,phys=make_md(cb,lens,prior,slots)
    raw_before=raw.clone();comp_before=comp.view(torch.uint8).clone();main_before=main.clone()
    pos=ix([j for n,p in zip(lens,prior) for j in range(p,p+n)],torch.int64).expand(3,-1).contiguous()
    self=NS(_metadata=lambda:(rm,cm),skip_topk=False,block_topk=512,index_n_heads=HQ,index_kv_heads=1,index_head_dim=HD,
        indexer_dtype=F,token_topk=2048,compress_ratio=R,topk_backend="auto",rotary_emb=rope,
        q_layernorm=NS(weight=qw,variance_epsilon=1e-6),k_layernorm=NS(weight=kw),
        raw_key_cache=NS(kv_cache=raw,rope_position_offset=HD,rope_position_cache=raw[...,HD:].view(torch.int64)),
        compressed_key_cache=NS(kv_cache=comp))
    qk=torch.cat([t[0] for t in items]).contiguous();qkv=torch.cat([t[1] for t in items]).contiguous()
    seen_q.clear()
    out,main_out=layer.QSAIndexer.forward(self,qk,pos,attn=attn,qkv=qkv,slot_mapping=phys,main_kv_cache=main)
    torch.cuda.synchronize();assert len(seen_q)==1 and main_out is not None
    idxq=seen_q.pop()
    unused=[j for j in range(NPOOL) if j not in slots]
    untouched=bits(raw[unused],raw_before[unused]) and bits(comp.view(torch.uint8)[unused],comp_before[unused]) and bits(main[unused],main_before[unused])
    outputs=[]
    for j,(n,prev,s) in enumerate(zip(lens,prior,slots)):
        a,z=cu[j:j+2];selection_ok=True
        for row,position in zip(out[a:z].cpu().tolist(),range(prev,prev+n)):
            v=(position+1)//R
            selection_ok &= row==list(range(v))+[-1]*(512-v)
        outputs.append(dict(index_q=idxq[a:z].clone(),main_q=main_out[0][a:z].clone(),gate=main_out[1][a:z].clone(),
            selected=out[a:z].clone(),raw=raw[s].clone(),compressed=comp[s].clone(),main_kv=main[s].clone(),
            selection_exact=bool(selection_ok)))
    return outputs,untouched
def run(order,slots,alter=False):
    p=pool();b=builder_pair()
    items=[tuple(-x for x in data[i]) if alter and i!=order[0] else data[i] for i in order]
    # Populate history independently; no batch-dependent history is hidden.
    for i,s,item in zip(order,slots,items):
        if PRIOR[i]:step(p,b,[tuple(x[:PRIOR[i]] for x in item)], [0],[s])
    return step(p,b,[tuple(x[PRIOR[i]:] for x in item) for i,item in zip(order,items)],
                [PRIOR[i] for i in order],slots)
def checks(a,b):
    return {k:bits(v,b[k]) for k,v in a.items() if k!="selection_exact"}
def partition(n,cuts):
    item=fixture(n)
    def execute(parts):
        p=pool();b=builder_pair();s=0;outs=[]
        for c in parts:
            v,untouched=step(p,b,[tuple(x[s:s+c] for x in item)],[s],[1]);assert untouched
            outs.append(v[0]);s+=c
        assert s==n
        final=dict(outs[-1])
        for k in ("index_q","main_q","gate","selected"):
            final[k]=torch.cat([z[k].view(torch.uint8) for z in outs]).view(outs[0][k].dtype) if k=="index_q" else torch.cat([z[k] for z in outs])
        final["selection_exact"]=all(x["selection_exact"] for x in outs)
        return final
    a=execute([n]);b=execute(cuts)
    return dict(length=n,parts=cuts,checks=checks(a,b),selection_exact=a["selection_exact"] and b["selection_exact"])
save()
try:
 with torch.inference_mode():
    single={i:run([i],[SLOTS[i]])[0][0] for i in range(4)}
    for group,order0 in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
        for cond in ("batch","repeat","reordered","relocated","companions_changed"):
            order=order0[:]
            if cond=="reordered":order=order[::-1] if group!="mixed" else [1,0,3,2]
            slots=[SLOTS[i] for i in order] if cond!="relocated" else [8,6,4,2][:len(order)]
            alter=cond=="companions_changed"
            outs,untouched=run(order,slots,alter)
            for i,a in zip(order,outs):
                if alter and i!=order[0]:continue
                doc["rows"].append(dict(group=group,condition=cond,request=i,checks=checks(a,single[i]),slots_untouched=untouched,selection_exact=a["selection_exact"] and single[i]["selection_exact"]))
            save()
    for n,cuts in [(65,[64,1]),(129,[64,65]),(193,[64,64,65]),(129,[63,66]),(9,[3,1,5]),(1024,[256,256,256,256])]:
        doc["partitions"].append(partition(n,cuts));save()
    doc["pass_gate"]=all(r["slots_untouched"] and r["selection_exact"] and all(r["checks"].values()) for r in doc["rows"]) and all(r["selection_exact"] and all(r["checks"].values()) for r in doc["partitions"])
except Exception as e:
    doc["error"]=type(e).__name__+": "+str(e)
    raise
finally:
    layer.qsa_prepare=old_prepare
    save()
print("INDEXER_GATE",len(doc["rows"]),len(doc["partitions"]),doc["pass_gate"],flush=True)
