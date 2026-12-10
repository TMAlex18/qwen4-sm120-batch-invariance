"""Exercise the pinned PLE gate, real metadata builder, and short-conv dispatch.

Synthetic projections/state only; no model weight changes.
"""
import hashlib, inspect, json, sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.models.qwen4_exp.nvidia import ple_layer
from vllm.models.qwen4_exp.common.ops import ple as ops
from vllm.v1.attention.backends import short_conv_attn as sc
from vllm.v1.attention.backends import mamba_attn as ma
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

report_path=Path(sys.argv[1])
assert not report_path.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={m.__name__:sha(m.__file__) for m in (ple_layer,ops,sc,ma)}
expected={
    ple_layer.__name__:"b344ea19def91955d54e43df517b605f39d5029ffb7332c43e8676699ee49bbd",
    ops.__name__:"02007290ab1a692d3a187501fb0943b7ce3676bc8ace463dedd98cd92e4cdd33",
    sc.__name__:"81bd351db1041cd6d192ceeae3b3969da843e6eb419de7c539fcc9be30891c3f",
    ma.__name__:"b91d654fff31c2119a22e47ebbfc34bc1f03ab869c3f0efcdb69dc92cee4e75c",
}
assert sources==expected
assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.mem_get_info()[0]>4*2**30
torch.cuda.set_per_process_memory_fraction(.025)
torch.manual_seed(20261208)
torch.backends.cuda.matmul.allow_tf32=False
D="cuda";T=torch.bfloat16;H=2048;C=8192;K=4;DIL=3;W=9;POOL=10
LENS=[1,1,65,129];PRIOR=[67,0,0,64];PREFILL=[False,True,True,True];SLOTS=[1,3,5,7]
doc=dict(scope="synthetic PLE gate, actual builder and layer dispatch, non-spec Eager only",
         device=torch.cuda.get_device_name(),capability=[12,0],seed=20261208,
         sources=sources,probe_sha256=sha(__file__),shape=dict(hidden=H,channels=C,width=K,dilation=DIL,state=W),
         lengths=LENS,prior=PRIOR,rows=[],partitions=[],reference=[],pass_gate=False)
def save():
    p=report_path.with_suffix(".tmp");p.write_text(json.dumps(doc,indent=2,allow_nan=False));p.replace(report_path)
def rand(shape,scale=.3):return (torch.randn(shape,device=D,dtype=torch.float32)*scale).to(T)
def ix(a):return torch.tensor(a,dtype=torch.int32,device=D)
def starts(lens):
    cu=[0]
    for n in lens:cu.append(cu[-1]+n)
    return cu
def bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and bool(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
def metric(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    a32,b32=a.float(),b.float()
    return dict(exact=bits(a,b),finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
        rel_l2=float(torch.linalg.vector_norm(a32-b32)/torch.linalg.vector_norm(b32).clamp_min(1e-12)))
def builder():
    config=NS(cache_config=NS(enable_prefix_caching=False,use_replayssm=False,replayssm_buffer_len=None),
        scheduler_config=NS(max_num_seqs=8),speculative_config=None,num_speculative_tokens=0,
        parallel_config=NS(decode_context_parallel_size=1),
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.NONE,max_cudagraph_capture_size=None))
    spec=MambaSpec(block_size=1088,shapes=((C,W),),dtypes=(T,),mamba_type=MambaAttentionBackendEnum.SHORT_CONV)
    return sc.PleShortConvAttentionMetadataBuilder(spec,["ple"],config,torch.device(D))
def metadata(b,lens,prior,slots,prefill):
    cu=torch.tensor(starts(lens),dtype=torch.int32);seq=torch.tensor([p+n for p,n in zip(prior,lens)],dtype=torch.int32)
    m=CommonAttentionMetadata(query_start_loc=cu.cuda(),query_start_loc_cpu=cu,
        seq_lens=seq.cuda(),num_reqs=len(lens),num_actual_tokens=sum(lens),
        max_query_len=max(lens),max_seq_len=int(seq.max()),block_table_tensor=ix(slots).view(-1,1),
        slot_mapping=torch.arange(sum(lens),device=D,dtype=torch.int64),
        is_prefilling=torch.tensor(prefill,dtype=torch.bool),seq_lens_cpu_upper_bound=seq)
    md=b.build(0,m)
    assert isinstance(md,sc.PleShortConvAttentionMetadata)
    assert md.spec_sequence_masks is None and md.checkpoint is None
    expected_d=sum(n==1 and (not pf or p>0) for n,p,pf in zip(lens,prior,prefill))
    assert md.num_decodes==expected_d and md.num_decode_tokens==expected_d
    assert md.num_prefills==len(lens)-expected_d and md.num_actual_tokens==sum(lens)
    assert md.state_indices_tensor.cpu().tolist()==slots
    if md.num_decodes:assert md.has_initial_states_d.cpu().tolist()==[p>0 for p in prior[:expected_d]]
    if md.num_prefills:
        assert md.query_start_loc_p.cpu().tolist()==starts(lens[expected_d:])
        assert md.has_initial_states_p.cpu().tolist()==[p>0 for p in prior[expected_d:]]
    return md
def fixture(n):return rand((n,C)),rand((n,H)),rand((n,C))
data=[fixture(n) for n in LENS]
norm=[rand((C,),.03) for _ in range(3)];weight=rand((C,K),.25);initial=rand((POOL,C,W),.25)
layer=NS(short_conv_dilation=DIL)
def gate(t):
    return ops.ple_gate(*t,*norm,1e-6)
def run(b,order,slots,layout="DS",alter=False):
    p=initial.clone()
    if layout=="SD":p=p.transpose(1,2).contiguous().transpose(1,2)
    for i,s in zip(order,slots):p[s].copy_(initial[SLOTS[i]])
    items=[]
    for i,s in zip(order,slots):
        v=data[i]
        if alter and i!=order[0]:v=tuple(-x for x in v);p[s].neg_()
        items.append(v)
    before=p.clone();lens=[LENS[i] for i in order];cu=starts(lens)
    z=tuple(torch.cat([item[j] for item in items]).contiguous() for j in range(3))
    md=metadata(b,lens,[PRIOR[i] for i in order],slots,[PREFILL[i] for i in order])
    gated,conv=gate(z);gated0=gated.clone();conv0=conv.clone()
    ple_layer.Qwen4ExpPLELayer._short_conv_dilated_dispatch(layer,conv,gated,z[2],md,p,weight)
    torch.cuda.synchronize()
    unused=[i for i in range(POOL) if i not in slots]
    untouched=bits(p[unused],before[unused]) and bits(conv,conv0)
    out=[]
    for j,(i,s) in enumerate(zip(order,slots)):
        out.append(dict(gate=gated0[cu[j]:cu[j+1]].clone(),conv_input=conv[cu[j]:cu[j+1]].clone(),
            output=gated[cu[j]:cu[j+1]].clone(),state=p[s].clone()))
    return out,untouched
def state_ref(conv,prior_state,has_prior):
    h=prior_state.T if has_prior else torch.zeros((W,C),device=D,dtype=T)
    return torch.cat([h,conv],dim=0)[-W:].T.contiguous()
def partition(b,n,cuts,has_prior,tail_decode=False):
    item=fixture(n);g,x=gate(item)
    def execute(parts):
        p=initial.clone();out=[];start=0
        for count in parts:
            prior=(64 if has_prior else 0)+start
            # A true decode after an already computed prefix is legal.
            pf=not (tail_decode and start>0 and count==1)
            md=metadata(b,[count],[prior],[1],[pf])
            res=g[start:start+count].clone();inp=x[start:start+count].contiguous()
            ple_layer.Qwen4ExpPLELayer._short_conv_dilated_dispatch(layer,inp,res,item[2][start:start+count],md,p,weight)
            out.append(res);start+=count
        assert start==n
        return torch.cat(out),p[1]
    whole,hs=execute([n]);chunked,cs=execute(cuts)
    return dict(length=n,parts=cuts,has_prior=has_prior,tail_decode=tail_decode,output=metric(chunked,whole),state=metric(cs,hs),
        state_reference=bits(cs,state_ref(x,initial[1],has_prior)))
try:
    with torch.inference_mode():
        b=builder()
        single={i:run(b,[i],[SLOTS[i]])[0][0] for i in range(4)}
        for i in range(4):
            doc["reference"].append(dict(request=i,state_exact=bits(single[i]["state"],state_ref(single[i]["conv_input"],initial[SLOTS[i]],PRIOR[i]>0))))
        for group,order0 in (("decode",[0]),("prefill",[1,2,3]),("mixed",[0,1,2,3])):
            for cond in ("batch","repeat","reordered","relocated","strided_SD","companions_changed"):
                order=order0[:]
                if cond=="reordered":order=[0,3,2,1] if group=="mixed" else list(reversed(order))
                slots=[SLOTS[i] for i in order] if cond!="relocated" else [8,6,4,2][:len(order)]
                alter=cond=="companions_changed";layout="SD" if cond=="strided_SD" else "DS"
                actual,untouched=run(b,order,slots,layout,alter)
                for i,a in zip(order,actual):
                    if alter and i!=order[0]:continue
                    doc["rows"].append(dict(group=group,condition=cond,request=i,slots_untouched=untouched,checks={k:metric(v,single[i][k]) for k,v in a.items()}))
                save()
        for n,cuts,prior,tail in [(65,[64,1],False,True),(129,[64,65],False,False),(193,[64,64,65],False,False),
                                  (129,[64,65],True,False),(65,[64,1],True,True),(3,[1,2],False,False),(9,[2,7],True,False)]:
            doc["partitions"].append(partition(b,n,cuts,prior,tail));save()
        doc["pass_gate"]=all(r["slots_untouched"] and all(v["exact"] and v["finite"] for v in r["checks"].values()) for r in doc["rows"]) and all(r["state_exact"] for r in doc["reference"]) and all(r["output"]["exact"] and r["state"]["exact"] and r["state_reference"] for r in doc["partitions"])
except Exception as e:
    doc["error"]=type(e).__name__+": "+str(e)
    raise
finally:save()
print("PLE_GATE",len(doc["rows"]),len(doc["partitions"]),doc["pass_gate"],flush=True)
