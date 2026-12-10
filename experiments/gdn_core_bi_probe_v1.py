"""Isolated SM120 GDN convolution/prep/decode and mixed-step route probe.

No installed package, weights, scheduler, or serving config is modified.
The prefill call uses standalone cu_seqlens metadata, not the engine builder.
"""
import hashlib
import inspect
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn as conv_prefill, causal_conv1d_update as conv_decode
from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import gdn_prefill_conv, gdn_prefill_conv_supported
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule as fla,
    fused_post_conv_prep as prep,
    fused_sigmoid_gating_delta_rule_update as recurrent,
    fused_recurrent_gated_delta_rule_packed_decode as packed,
)

dest = Path(sys.argv[1])
assert not dest.exists()
assert torch.cuda.get_device_capability() == (12,0) and torch.cuda.mem_get_info()[0] > 4*2**30
torch.cuda.set_per_process_memory_fraction(.025)
torch.manual_seed(20261207)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision("highest")
D="cuda"; T=torch.bfloat16
HK,HV,K,V,W=16,32,128,128,4
C=2*HK*K+HV*V
NPOOL=9
LENS=(1,1,65,129)
SLOTS=(1,3,5,7)
INITIAL=(True,True,False,True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={p.name:sha(p) for p in {Path(inspect.getfile(inspect.unwrap(fn))) for fn in (conv_prefill,conv_decode,gdn_prefill_conv,prep,fla,recurrent,packed)}}
report=dict(device=torch.cuda.get_device_name(),capability=[12,0],torch=str(torch.__version__),seed=20261207,
    scope="synthetic GDN core, BF16 input/conv state, FP32 recurrent state, no MTP or checkpoints",
    shape=dict(key_heads=HK,value_heads=HV,key_dim=K,value_dim=V,width=W),
    lengths=list(LENS),source_sha256=sources,probe_sha256=sha(__file__),
    rows=[],conv_reference=[],groups={},fused_supported=None)

def save():
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
    tmp.replace(dest)

def rand(shape,dtype=T,scale=1):
    return (torch.randn(shape,device=D,dtype=torch.float32)*scale).to(dtype)
def ix(vals):return torch.tensor(vals,dtype=torch.int32,device=D)
def flag(vals):return torch.tensor(vals,dtype=torch.bool,device=D)
def starts(lens):
    x=[0]
    for n in lens:x.append(x[-1]+n)
    return x
def bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and bool(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
def metrics(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    x,y=a.float(),b.float()
    return dict(exact=bits(a,b),finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
        rel_l2=float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y).clamp_min(1e-12)))
raw=[rand((n,C),scale=.4) for n in LENS]
aa=[rand((n,HV),scale=.4) for n in LENS]
bb=[rand((n,HV),scale=.4) for n in LENS]
w=rand((C,W),scale=.3); A=rand((HV,),torch.float32,.2); bias=rand((HV,),scale=.2)
conv0=rand((NPOOL,C,W-1),scale=.25)
ssm0=rand((NPOOL,HV,V,K),torch.float32,.01)
fields=("q","k","v","g","beta")

def unpack(z):
    q,k,v=z.split([HK*K,HK*K,HV*V],dim=-1)
    return q.contiguous().view(1,-1,HK,K),k.contiguous().view(1,-1,HK,K),v.contiguous().view(1,-1,HV,V)

def prepare(z,a,b):
    return prep(conv_output=z.contiguous(),a=a.contiguous(),b=b.contiguous(),A_log=A,dt_bias=bias,
                num_k_heads=HK,head_k_dim=K,head_v_dim=V,apply_l2norm=True,output_g_exp=False)

def run(order,route,slots=None,layout="DS",alter=False):
    # Decode rows are always the prefix, matching the engine's non-spec ordering.
    slots=list(SLOTS[:len(order)] if slots is None else slots)
    assert len(set(slots))==len(order) and 0 not in slots
    lens=[LENS[i] for i in order]; cu=starts(lens)
    dec=sum(i<2 for i in order)
    assert all(i<2 for i in order[:dec]) and all(i>=2 for i in order[dec:])
    cp=conv0.clone()
    if layout=="SD":cp=cp.transpose(1,2).contiguous().transpose(1,2)
    sp=ssm0.clone()
    for i,s in zip(order,slots):
        cp[s].copy_(conv0[SLOTS[i]]);sp[s].copy_(ssm0[SLOTS[i]])
    xs=[];as_=[];bs=[]
    for i,s in zip(order,slots):
        x=raw[i];a=aa[i];b=bb[i]
        if alter and i!=order[0]:
            x=-x;a=-a;b=-b;cp[s].neg_();sp[s].neg_()
        xs.append(x);as_.append(a);bs.append(b)
    x=torch.cat(xs).contiguous();a=torch.cat(as_).contiguous();b=torch.cat(bs).contiguous()
    cp_before=cp.clone();sp_before=sp.clone()
    indices=ix(slots);init=flag([INITIAL[i] for i in order])
    if route=="fused_prefill":
        assert dec==0
        assert gdn_prefill_conv_supported(x,w,cp,K,V)
        p=gdn_prefill_conv(x,w,cp,ix(cu),indices,init,a,b,A,bias,HK,K,output_g_exp=False)
        z=None
    elif route=="shared_conv":
        assert dec>0 and dec<len(order)
        z=conv_prefill(x.T,w,None,cp,ix(cu),cache_indices=indices,has_initial_state=init,activation="silu").T.contiguous()
        p=prepare(z[dec:],a[dec:],b[dec:])
    else:
        assert route in ("split","packed_decode")
        pieces=[]
        if dec:
            zd=conv_decode(x[:dec].clone(),cp,w,None,"silu",conv_state_indices=indices[:dec],validate_data=True)
            pieces.append(zd)
        if dec<len(order):
            zp=conv_prefill(x[dec:].T,w,None,cp,ix(starts(lens[dec:])),cache_indices=indices[dec:],
                has_initial_state=init[dec:],activation="silu").T.contiguous()
            pieces.append(zp)
            p=prepare(zp,a[dec:],b[dec:])
        else:p=None
        z=torch.cat(pieces)
    outputs=[]
    if dec:
        assert z is not None
        if route=="packed_decode":
            assert dec==len(order)
            o=torch.empty((dec,1,HV,V),dtype=T,device=D)
            packed(mixed_qkv=z[:dec].contiguous(),a=a[:dec],b=b[:dec],A_log=A,dt_bias=bias,
                scale=K**-.5,initial_state=sp,out=o,ssm_state_indices=indices[:dec],use_qk_l2norm_in_kernel=True)
            outputs.append(o[:,0].clone())
        else:
            q,k,v=unpack(z[:dec])
            o,_=recurrent(A_log=A,a=a[:dec],b=b[:dec],dt_bias=bias,q=q,k=k,v=v,
                initial_state=sp,inplace_final_state=True,cu_seqlens=ix(list(range(dec+1))),
                ssm_state_indices=indices[:dec],use_qk_l2norm_in_kernel=True)
            outputs.append(o[0].clone())
    if dec<len(order):
        init_state=torch.stack([sp[s] if INITIAL[i] else torch.zeros_like(sp[s]) for i,s in zip(order[dec:],slots[dec:])])
        o,last=fla(*(v.unsqueeze(0).contiguous() for v in p),initial_state=init_state,output_final_state=True,
            cu_seqlens=ix(starts(lens[dec:])),use_qk_l2norm_in_kernel=False)
        sp[indices[dec:].long()]=last
        outputs.append(o[0])
    y=torch.cat(outputs);torch.cuda.synchronize()
    unused=[j for j in range(NPOOL) if j not in slots]
    untouched=bits(cp[unused],cp_before[unused]) and bits(sp[unused],sp_before[unused])
    results=[]
    for j,(i,s) in enumerate(zip(order,slots)):
        lo,hi=cu[j],cu[j+1]
        d=dict(output=y[lo:hi].clone(),recurrent_state=sp[s].clone(),conv_state=cp[s].clone())
        if z is not None:d["conv"]=z[lo:hi].clone()
        if j>=dec:
            for name,t in zip(fields,p):d[name]=t[lo-dec:hi-dec].clone()
        results.append(d)
    return results,untouched

def compare(group,condition,order,route,expected,slots=None,layout="DS",alter=False):
    actual,untouched=run(order,route,slots,layout,alter)
    for i,item in zip(order,actual):
        if alter and i!=order[0]:continue
        ref=expected[i]
        shared=sorted(set(item)&set(ref))
        assert set(("output","recurrent_state","conv_state"))<=set(shared)
        report["rows"].append(dict(group=group,condition=condition,request=i,route=route,layout=layout,
            slots_untouched=untouched,checks={k:metrics(item[k],ref[k]) for k in shared}))
    save()
    print("GDN_CORE_CASE",group,condition,flush=True)

def conv_ref(i):
    x=raw[i];hist=conv0[SLOTS[i]].T if INITIAL[i] else torch.zeros((W-1,C),device=D,dtype=T)
    seq=torch.cat([hist,x]).float()
    y=F.silu((seq.unfold(0,W,1)*w.float()[None,:,:]).sum(-1)).to(T)
    return y,torch.cat([hist,x])[-(W-1):].T.contiguous()

def group_summary():
    for group in sorted({r["group"] for r in report["rows"]}):
        rs=[r for r in report["rows"] if r["group"]==group]
        report["groups"][group]=dict(rows=len(rs),exact=sum(r["slots_untouched"] and all(v["exact"] and v["finite"] for v in r["checks"].values()) for r in rs),
            per_field={k:dict(n=sum(k in r["checks"] for r in rs),exact=sum(r["checks"][k]["exact"] for r in rs if k in r["checks"]))
                       for k in sorted({k for r in rs for k in r["checks"]})})

save()
try:
 with torch.inference_mode():
    single={i:run([i],"split")[0][0] for i in range(4)}
    for i in range(4):
        y,s=conv_ref(i)
        report["conv_reference"].append(dict(request=i,mode="decode" if i<2 else "prefill",
            conv=metrics(single[i]["conv"],y),state=metrics(single[i]["conv_state"],s)))
    save()
    for group,order in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
        compare(group,"batch",order,"split",single)
        compare(group,"repeat",order,"split",single)
        rev=list(reversed(order)) if group!="mixed" else [1,0,3,2]
        compare(group,"reordered",rev,"split",single)
        compare(group,"relocated",order,"split",single,slots=[6,2,4,1][:len(order)])
        compare(group,"strided_SD",order,"split",single,layout="SD")
        compare(group,"companions_changed",order,"split",single,alter=True)
    compare("route_control","shared_conv",[0,1,2,3],"shared_conv",single)
    compare("route_control","packed_decode",[0,1],"packed_decode",single)
    report["fused_supported"]=bool(gdn_prefill_conv_supported(raw[2],w,conv0,K,V))
    if report["fused_supported"]:
        compare("route_control","fused_prefill",[2,3],"fused_prefill",single)
    group_summary()
except Exception as exc:
    report["error"]=type(exc).__name__+": "+str(exc)
    raise
finally:
    group_summary()
    save()
print("GDN_CORE_DONE",json.dumps(report["groups"]),flush=True)
