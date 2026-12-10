# SPDX-License-Identifier: Apache-2.0
"""Unvalidated isolated threshold + compaction probe; not an overlay path.

Use torch.topk only for the cutoff, never its arbitrary tied membership.
Every output row has an explicit certificate status. Callers of this probe
must check all statuses; no silent fallback or runtime acceptance.
"""
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _compact(logits,visible,cutoffs,output,status,s0,s1,o0,o1,
             WIDTH:tl.constexpr, BLOCK:tl.constexpr,K:tl.constexpr):
    row=tl.program_id(0)
    v=tl.load(visible+row)
    ids=tl.arange(0,BLOCK)
    valid=(ids<WIDTH)&(ids<v)
    x=tl.load(logits+row*s0+ids*s1,valid,other=0.0)
    finite=tl.sum((valid & ((x!=x)|(tl.abs(x)==float("inf")))).to(tl.int32),0)==0
    geom=(v>=0)&(v<=WIDTH)
    out_ids=tl.arange(0,K)
    if v<=K:
        ok=geom&finite
        tl.store(output+row*o0+out_ids*o1,tl.where(ok & (out_ids<v),out_ids,-1))
        tl.store(status+row,ok.to(tl.int32))
    else:
        cutoff=tl.load(cutoffs+row)
        above=valid&(x>cutoff)
        tied=valid&(x==cutoff)
        count_above=tl.sum(above.to(tl.int32),0)
        count_equal=tl.sum(tied.to(tl.int32),0)
        good_cutoff=(cutoff==cutoff)&(tl.abs(cutoff)<float("inf"))&(count_above<K)&(count_above+count_equal>=K)
        tie_rank=tl.cumsum(tied.to(tl.int32),0)
        keep=above | (tied & (tie_rank<=K-count_above))
        count_keep=tl.sum(keep.to(tl.int32),0)
        rank=tl.cumsum(keep.to(tl.int32),0)-1
        ok=geom&finite&good_cutoff&(count_keep==K)
        # On a rejected row, the caller receives an explicit all -1 result.
        if ok:
            tl.store(output+row*o0+rank*o1,ids,keep)
        else:
            tl.store(output+row*o0+out_ids*o1,-1)
        tl.store(status+row,ok.to(tl.int32))

def _geometry(logits,visible,output):
    if (
        logits.ndim!=2 or logits.dtype!=torch.float32 or not logits.is_cuda
        or not 1<=logits.shape[0]<=258 or not 1<=logits.shape[1]<=4896
        or visible.shape!=(logits.shape[0],) or visible.dtype!=torch.int32
        or output.shape!=(logits.shape[0],512) or output.dtype!=torch.int32
        or visible.device!=logits.device or output.device!=logits.device
        or not visible.is_contiguous() or not output.is_contiguous()
        or not logits.is_contiguous()
    ):raise ValueError("unsupported isolated threshold geometry")
    return logits.shape

def threshold_probe(logits,visible,output):
    """Return a per-row int32 certificate, writing candidate IDs in output."""
    rows,width=_geometry(logits,visible,output)
    if width>512:
        ids=torch.arange(width,device=logits.device,dtype=torch.int32)
        masked=torch.where(ids[None,:]<visible[:,None],logits,-torch.inf)
        # Only the order statistic is consumed. The certificate validates its
        # exactness using count(>) < 512 <= count(>=), independently of indices.
        cutoff=torch.topk(masked,512,dim=-1,largest=True,sorted=False).values.amin(dim=-1).contiguous()
    else:
        cutoff=torch.empty((rows,),dtype=torch.float32,device=logits.device)
    return compact_with_cutoff(logits,visible,output,cutoff)

def compact_with_cutoff(logits,visible,output,cutoff):
    # Probe entry for adversarial injected cutoffs. Call with same geometry as
    # threshold_probe and a contiguous FP32 cutoff tensor of one value per row.
    if cutoff.dtype!=torch.float32 or cutoff.shape!=(logits.shape[0],) or cutoff.device!=logits.device or not cutoff.is_contiguous():
        raise ValueError("unsupported cutoff geometry")
    rows,width=_geometry(logits,visible,output)
    status=torch.empty((rows,),dtype=torch.int32,device=logits.device)
    _compact[(rows,)](logits,visible,cutoff,output,status,*logits.stride(),*output.stride(),
                    WIDTH=width,BLOCK=triton.next_power_of_2(width),K=512,num_warps=8)
    return status
