# SPDX-License-Identifier: Apache-2.0
"""Isolated graph-safe threshold candidate; not an accepted serving overlay.

Status 1: certified fast path; 2: exact finite-score cutoff recovery;
0: unsupported geometry/value domain. Strict caller enqueues a CUDA assertion.
"""
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _order_key(bits):
    # Signed zeros tie. All valid finite IEEE binary32 values map monotonically
    # to unsigned integer keys, including subnormals (no float FTZ arithmetic).
    bits=tl.where((bits&0x7fffffff)==0,0,bits).to(tl.uint32)
    return tl.where((bits&0x80000000)!=0,~bits,bits^0x80000000).to(tl.uint32)

@triton.jit
def _select(logits,visible,cutoffs,output,status,s0,s1,o0,o1,
            WIDTH:tl.constexpr,BLOCK:tl.constexpr,K:tl.constexpr):
    row=tl.program_id(0);v=tl.load(visible+row)
    ids=tl.arange(0,BLOCK);valid=(ids<WIDTH)&(ids<v)
    x=tl.load(logits+row*s0+ids*s1,valid,other=0.)
    raw=x.to(tl.uint32,bitcast=True)
    finite=tl.sum((valid&((raw&0x7f800000)==0x7f800000)).to(tl.int32),0)==0
    out_ids=tl.arange(0,K)
    if (v>=0)&(v<=WIDTH)&finite:
        if v<=K:
            tl.store(output+row*o0+out_ids*o1,tl.where(out_ids<v,out_ids,-1))
            tl.store(status+row,1)
        else:
            key=_order_key(raw)
            cut_raw=tl.load(cutoffs+row).to(tl.uint32,bitcast=True)
            threshold=_order_key(cut_raw)
            above=tl.sum((valid&(key>threshold)).to(tl.int32),0)
            equal=tl.sum((valid&(key==threshold)).to(tl.int32),0)
            fast=((cut_raw&0x7f800000)!=0x7f800000)&(above<K)&(above+equal>=K)
            result=tl.full((),1,tl.int32)
            if not fast:
                # Highest integer order key whose upper-tail cardinality is
                # at least K. A monotone 32-bit search, only on rejected cutoffs.
                threshold=tl.full((),0,tl.uint32)
                for i in range(32):
                    trial=threshold|(tl.full((),1,tl.uint32)<<(31-i))
                    n=tl.sum((valid&(key>=trial)).to(tl.int32),0)
                    threshold=tl.where(n>=K,trial,threshold).to(tl.uint32)
                result=tl.full((),2,tl.int32)
            greater=valid&(key>threshold);tied=valid&(key==threshold)
            n_gt=tl.sum(greater.to(tl.int32),0)
            n_eq=tl.sum(tied.to(tl.int32),0)
            rank_tie=tl.cumsum(tied.to(tl.int32),0)
            keep=greater|(tied&(rank_tie<=K-n_gt))
            rank=tl.cumsum(keep.to(tl.int32),0)-1
            if (n_gt<K)&(n_gt+n_eq>=K)&(tl.sum(keep.to(tl.int32),0)==K):
                tl.store(output+row*o0+rank*o1,ids,keep)
                tl.store(status+row,result)
            else:
                tl.store(output+row*o0+out_ids*o1,-1)
                tl.store(status+row,0)
    else:
        tl.store(output+row*o0+out_ids*o1,-1)
        tl.store(status+row,0)

def _geometry(logits,visible,output):
    if (logits.ndim!=2 or logits.dtype!=torch.float32 or not logits.is_cuda
        or not 1<=logits.shape[0]<=258 or not 1<=logits.shape[1]<=4896
        or visible.shape!=(logits.shape[0],) or visible.dtype!=torch.int32
        or output.shape!=(logits.shape[0],512) or output.dtype!=torch.int32
        or visible.device!=logits.device or output.device!=logits.device
        or not logits.is_contiguous() or not visible.is_contiguous() or not output.is_contiguous()):
        raise ValueError("unsupported threshold recovery geometry")
    return logits.shape

def select_with_status(logits,visible,output,cutoff=None):
    rows,width=_geometry(logits,visible,output)
    if cutoff is None:
        if width>512:
            ids=torch.arange(width,device=logits.device,dtype=torch.int32)
            masked=torch.where(ids[None,:]<visible[:,None],logits,-torch.inf)
            cutoff=torch.topk(masked,512,dim=-1,largest=True,sorted=False).values.amin(-1).contiguous()
        else:cutoff=torch.empty((rows,),dtype=torch.float32,device=logits.device)
    if (cutoff.shape!=(rows,) or cutoff.dtype!=torch.float32 or cutoff.device!=logits.device or not cutoff.is_contiguous()):
        raise ValueError("unsupported cutoff geometry")
    status=torch.empty((rows,),dtype=torch.int32,device=logits.device)
    _select[(rows,)](logits,visible,cutoff,output,status,*logits.stride(),*output.stride(),
                    WIDTH=width,BLOCK=triton.next_power_of_2(width),K=512,num_warps=8)
    return status

def strict_select(logits,visible,output,cutoff=None):
    status=select_with_status(logits,visible,output,cutoff)
    # No host read or synchronize. Stream-ordered assertion before consumers;
    # malformed inputs poison the CUDA context, so negative tests use a child.
    torch._assert_async((status!=0).all(),"Qwen4 threshold invalid score or geometry")
    return status
