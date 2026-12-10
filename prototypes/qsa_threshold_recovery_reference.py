"""CPU verification of binary32 rank-key recovery used only on bad cutoffs."""
import struct,math
from pathlib import Path
def key(x):
    b=struct.unpack("<I",struct.pack("<f",x))[0]
    if b&0x7fffffff==0:b=0
    return (b^0xffffffff) if b&0x80000000 else (b^0x80000000)
def recover(a,visible,k=512):
    if type(visible) is not int or not 0<=visible<=len(a) or k<1 or not all(math.isfinite(x) for x in a[:visible]):
        raise ValueError("unsupported domain")
    if visible<=k:return list(range(visible))+[-1]*(k-visible)
    keys=[key(x) for x in a[:visible]];t=0
    for i in range(31,-1,-1):
        trial=t|(1<<i)
        if sum(x>=trial for x in keys)>=k:t=trial
    above=sum(x>t for x in keys);equal=sum(x==t for x in keys)
    assert above<k<=above+equal
    need=k-above;out=[]
    for i,x in enumerate(keys):
        if x>t:out.append(i)
        elif x==t and need:out.append(i);need-=1
    assert len(out)==k
    return out
