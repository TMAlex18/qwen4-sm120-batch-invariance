"""CPU-only semantics of exact cutoff + canonical logical-ID compaction.

Independent of torch and of the pinned stable-sort implementation.
Finite valid FP32 scores only. Ignore all invalid-tail values.
"""
import heapq
import math

def domain(scores,visible,k=512):
    if type(visible) is not int or type(k) is not int or k<1 or not 0<=visible<=len(scores):
        raise ValueError("invalid geometry")
    a=scores[:visible]
    if not all(math.isfinite(x) for x in a):
        raise ValueError("nonfinite valid score")
    return a

def oracle(scores,visible,k=512):
    a=domain(scores,visible,k)
    chosen=sorted(sorted(range(len(a)),key=lambda i:(-a[i],i))[:k])
    return chosen+[-1]*(k-len(chosen))

def from_cutoff(scores,visible,cutoff,k=512):
    a=domain(scores,visible,k)
    if visible<=k:return list(range(visible))+[-1]*(k-visible)
    if not math.isfinite(cutoff):raise ValueError("nonfinite cutoff")
    greater=sum(x>cutoff for x in a)
    equal=sum(x==cutoff for x in a)
    if not greater<k<=greater+equal:raise ValueError("incorrect cutoff")
    ties_remaining=k-greater
    chosen=[]
    for i,x in enumerate(a):
        if x>cutoff:chosen.append(i)
        elif x==cutoff and ties_remaining:
            chosen.append(i);ties_remaining-=1
    assert len(chosen)==k and ties_remaining==0
    return chosen

def threshold_select(scores,visible,k=512):
    a=domain(scores,visible,k)
    cutoff=heapq.nlargest(k,a)[-1] if visible>k else None
    return from_cutoff(scores,visible,cutoff,k)
