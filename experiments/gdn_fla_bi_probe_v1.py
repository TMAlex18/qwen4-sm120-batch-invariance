"""Synthetic GDN FLA/Triton batch and chunk invariance on the pinned SM120 runtime."""
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys

import torch
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule as fla
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.third_party.flash_linear_attention.ops import fused_sigmoid_gating_delta_rule_update

dest = Path(sys.argv[1])
assert not dest.exists()
assert torch.cuda.get_device_capability() == (12, 0)
assert FLA_CHUNK_SIZE == 64 and torch.cuda.mem_get_info()[0] >= 4*2**30
torch.cuda.set_per_process_memory_fraction(.02)
torch.manual_seed(20261206)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
D = "cuda"
T = torch.bfloat16
K, V, HK, HV = 128, 128, 16, 32
lengths = [63, 64, 65, 127, 128, 129, 193]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources = [Path(inspect.getfile(inspect.unwrap(fn))) for fn in (fla, fused_sigmoid_gating_delta_rule_update)]
report = dict(device=torch.cuda.get_device_name(), capability=[12,0],
              torch=str(torch.__version__), seed=20261206, chunk_size=64,
              shape=dict(key_heads=HK,value_heads=HV,key_dim=K,value_dim=V),
              scope="synthetic BF16 QKV, FP32 recurrent state, log gate; no serving changes",
              probe_sha256=sha(__file__),
              source_sha256={p.name:sha(p) for p in sources},
              rows=[], reference=[], partition=[], pass_gate=False)

def save():
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(dest)

def rand(shape, dtype=T, scale=1):
    return (torch.randn(shape,device=D,dtype=torch.float32)*scale).to(dtype)

def bits(a,b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

def err(a,b):
    x,y=a.float(),b.float()
    return float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y).clamp_min(1e-12))

def cu(lens):
    starts=[0]
    for n in lens: starts.append(starts[-1]+n)
    return torch.tensor(starts,device=D,dtype=torch.int32)

def fixture(n):
    q=torch.nn.functional.normalize(rand((n,HK,K),torch.float32),dim=-1).to(T)
    k=torch.nn.functional.normalize(rand((n,HK,K),torch.float32),dim=-1).to(T)
    v=rand((n,HV,V),scale=.5)
    g=-torch.rand((n,HV),device=D,dtype=torch.float32)*.12
    b=torch.rand((n,HV),device=D,dtype=torch.float32)
    s=rand((HV,V,K),torch.float32,.01)
    return (q,k,v,g,b),s

def run(items):
    tensors,states=zip(*items)
    lens=[x[0].shape[0] for x in tensors]
    inp=[torch.cat([x[i] for x in tensors],dim=0).unsqueeze(0).contiguous() for i in range(5)]
    state=torch.stack(states).contiguous()
    out,last=fla(*inp,initial_state=state,output_final_state=True,cu_seqlens=cu(lens),
                 use_qk_l2norm_in_kernel=False)
    torch.cuda.synchronize()
    assert out.dtype==T and last.dtype==torch.float32
    return list(zip(out[0].split(lens,dim=0),last.unbind(0)))

def fp32_reference(item):
    (q,k,v,g,b),state=item
    state=state.clone()
    q=q.float().repeat_interleave(HV//HK,dim=1)
    k=k.float().repeat_interleave(HV//HK,dim=1)
    out=[]
    for i in range(q.shape[0]):
        state=state*g[i].exp()[:,None,None]
        old=torch.bmm(state,k[i].unsqueeze(-1)).squeeze(-1)
        delta=(v[i].float()-old)*b[i,:,None]
        state=state+delta[:,:,None]*k[i,:,None,:]
        out.append(torch.bmm(state,q[i].unsqueeze(-1)).squeeze(-1)/math.sqrt(K))
    return torch.stack(out),state

def compare(actual, expected):
    o,s=actual;ro,rs=expected
    return dict(output_exact=bool(bits(o,ro)),state_exact=bool(bits(s,rs)),
                output_rel_l2=err(o,ro),state_rel_l2=err(s,rs),
                finite=bool(torch.isfinite(o).all() and torch.isfinite(s).all()))

try:
 with torch.inference_mode():
    data=[fixture(n) for n in lengths]
    single=[run([d])[0] for d in data]
    for i,n in enumerate(lengths):
        fo,fs=fp32_reference(data[i])
        o,s=single[i]
        row=dict(length=n,output_rel_l2=err(o,fo),state_rel_l2=err(s,fs),
                 finite=bool(torch.isfinite(o).all() and torch.isfinite(s).all()))
        report["reference"].append(row)
    save()
    orders=[("ragged",list(range(7)),False),("reverse",list(reversed(range(7))),False),
            ("duplicates",[2,2,2,2],False),("pair",[4,1],False),
            ("changed_companions",list(range(7)),True),("repeat",list(range(7)),False)]
    for label,order,alter in orders:
        items=[]
        for i in order:
            item=data[i]
            if alter and i!=0:
                ts,s=item
                item=(tuple(-x if j==2 else x for j,x in enumerate(ts)),-s)
            items.append(item)
        outs=run(items)
        for i,actual in zip(order,outs):
            if alter and i!=0:continue
            report["rows"].append(dict(condition=label,request=i,length=lengths[i],
                                       **compare(actual,single[i])))
        save()
        print("GDN_CASE",label,flush=True)
    # Non-final splits on 64-token boundaries are the candidate contract.
    # Deliberately misaligned partitions are negative-control observations.
    for i in (2,3,4,5,6):
        ts,s=data[i];n=lengths[i]
        for cut in sorted({c for c in (1,63,64,65,128) if c<n}):
            first=run([(tuple(x[:cut] for x in ts),s)])[0]
            second=run([(tuple(x[cut:] for x in ts),first[1])])[0]
            actual=(torch.cat([first[0],second[0]],dim=0),second[1])
            report["partition"].append(dict(length=n,split=cut,aligned=cut%64==0,
                                            **compare(actual,single[i])))
        save()
        print("GDN_PARTITION",n,flush=True)
    # Compare zero-state batch against standalone with the same zero state.
    zeros=[(ts,torch.zeros_like(s)) for ts,s in data]
    zs=[run([x])[0] for x in zeros]
    for i,actual in enumerate(run(zeros)):
        report["rows"].append(dict(condition="zero_state",request=i,length=lengths[i],
                                    **compare(actual,zs[i])))
    report["pass_gate"]=(len(report["rows"])==35 and len(report["reference"])==7
        and all(r["output_exact"] and r["state_exact"] and r["finite"] for r in report["rows"])
        and all(r["finite"] and max(r["output_rel_l2"],r["state_rel_l2"])<=.025 for r in report["reference"]))
    report["aligned_partition_exact"]=all(r["output_exact"] and r["state_exact"] and r["finite"]
                                           for r in report["partition"] if r["aligned"])
except Exception as e:
    report["error"]=type(e).__name__+": "+str(e)
    raise
finally:
    save()
print("GDN_DONE", len(report["rows"]), len(report["partition"]), report["pass_gate"],
      report["aligned_partition_exact"], flush=True)
