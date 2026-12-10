"""Synthetic BF16 QSA multi-page correctness and repeatability audit."""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
from vllm import envs
from vllm.models.qwen4_exp.nvidia.ops import qsa as original

BASE_SHA = 'afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4'
CANDIDATE_SHA = '14dabc0b04a4a99c3b0fb57b0ecfa275e28246869fd7b626b7bb533f06229d6b'
sha = lambda p: hashlib.file_digest(Path(p).open('rb'), 'sha256').hexdigest()
candidate_path, report_path = map(Path, sys.argv[1:3])
assert not report_path.exists()
assert sha(original.__file__) == BASE_SHA and sha(candidate_path) == CANDIDATE_SHA
assert torch.cuda.get_device_capability() == (12, 0)
spec = importlib.util.spec_from_file_location('qsa_multipage_candidate', candidate_path)
candidate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = candidate
spec.loader.exec_module(candidate)
torch.manual_seed(20261205)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision('highest')
D, T = 'cuda', torch.bfloat16
PAGE, H, KV, DIM, RATIO, TOPK = 1088, 16, 2, 256, 4, 512
LENS = [63, 1089, 2051, 4097]
ROWS = [32, 45, 35, 40]
# Both layouts are disjoint physical pages; logical token values are unchanged.
layout_a = [[1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15], [4, 8, 12, 16]]
layout_b = [[32, 28, 24, 20], [31, 27, 23, 19], [30, 26, 22, 18], [29, 25, 21, 17]]
def rand(shape):
    return (torch.randn(shape, device=D, dtype=torch.float32) * .5).to(T)
K = [rand((n, KV, DIM)) for n in LENS]
V = [rand(x.shape) for x in K]
Q = [rand((n, H, DIM)) for n in ROWS]
G = [rand(x.shape) for x in Q]
def storage(layout):
    k = torch.zeros((33, PAGE, KV, DIM), device=D, dtype=T); v = torch.zeros_like(k)
    for i, n in enumerate(LENS):
        for j, slot in enumerate(layout[i][:math.ceil(n/PAGE)]):
            a = j*PAGE; b = min(a+PAGE,n)
            k[slot,:b-a].copy_(K[i][a:b]); v[slot,:b-a].copy_(V[i][a:b])
    return k,v
ka,va = storage(layout_a); kb,vb = storage(layout_b)
kalter, valter = ka.clone(), va.clone()
for i in (1,2,3):
    for slot in layout_a[i]:
        kalter[slot].neg_(); valter[slot].neg_()
def selected(pos):
    visible = (pos+1)//RATIO; count = min(visible,TOPK)
    return [j*visible//count for j in range(count)] if count else []
def logical_tokens(pos):
    return [g*RATIO+j for g in selected(pos) for j in range(RATIO)] + list(range(((pos+1)//RATIO)*RATIO,pos+1))
def ix(v,dtype=torch.int32): return torch.tensor(v,device=D,dtype=dtype)
def bits(a,b):
    return a.shape == b.shape and a.dtype == b.dtype == T and bool(torch.equal(a.contiguous().view(torch.int16),b.contiguous().view(torch.int16)))
def run(mod, bi, order, prefill, relocate=False, alter=False):
    envs.VLLM_BATCH_INVARIANT = bi
    layout = layout_b if relocate else layout_a
    k,v = (kb,vb) if relocate else (kalter,valter) if alter else (ka,va)
    qq=[];gg=[];pos=[];req=[];idx=[];sizes=[]
    for local,i in enumerate(order):
        offsets = list(range(ROWS[i])) if prefill else [ROWS[i]-1]
        ps = [LENS[i]-ROWS[i]+j for j in offsets];sizes.append(len(ps));qq.append(Q[i][offsets]);gg.append(G[i][offsets]);pos.extend(ps);req.extend([local]*len(ps))
        for p in ps:
            s=selected(p);idx.append(s+[-1]*(TOPK-len(s)))
    q=torch.cat(qq);gate=torch.cat(gg)
    o=mod.qsa_sparse_paged_attention(q,k,v,ix(idx),ix([layout[i] for i in order]),ix(req),prefill,output_gate=gate,positions=ix(pos,torch.int64),compress_ratio=RATIO)
    torch.cuda.synchronize();assert bool(torch.isfinite(o).all())
    out=[];start=0
    for n in sizes:out.append(o[start:start+n].clone());start+=n
    cfg=mod._select_config(len(q),KV,prefill,TOPK*RATIO+RATIO-1,False)
    return out,list(cfg)
def reference(i,j):
    pos=LENS[i]-ROWS[i]+j;ids=ix(logical_tokens(pos),torch.int64)
    k=K[i].index_select(0,ids).float().repeat_interleave(H//KV,dim=1)
    v=V[i].index_select(0,ids).float().repeat_interleave(H//KV,dim=1)
    score=torch.einsum('hd,shd->hs',Q[i][j].float(),k)/math.sqrt(DIM)
    return torch.einsum('hs,shd->hd',score.softmax(-1),v)*G[i][j].float().sigmoid()
def error(actual,ref):
    x=actual.float();d=x-ref
    return {'rel_l2':float(torch.linalg.vector_norm(d)/torch.linalg.vector_norm(ref).clamp_min(1e-12)), 'max_abs':float(d.abs().max())}
report={'device':torch.cuda.get_device_name(), 'source_sha256':BASE_SHA,'candidate_sha256':CANDIDATE_SHA,'dtype':'bfloat16','page':PAGE,'lengths':LENS,'rows':ROWS,'topk_blocks':TOPK,'compression_ratio':RATIO,'reference_rel_l2_limit':.015,'modes':{}}
def save():
    tmp=report_path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(report_path)
conditions=[('mixed',[0,1,2,3],False,False),('reverse',[3,2,1,0],False,False),('relocation',[0,1,2,3],True,False),('other_kv_changed',[0,1,2,3],False,True),('duplicate_long',[3,3,3,3],False,False),('pair',[1,2],False,False),('mixed_repeat',[0,1,2,3],False,False)]
with torch.inference_mode():
    for prefill in (True,False):
        label='prefill_config' if prefill else 'decode_config'
        ref_off=[];ref_on=[];original_same=[];ref_errors=[];configs=[]
        for i in range(4):
            old,_=run(original,False,[i],prefill);off,_=run(candidate,False,[i],prefill);on,cfg=run(candidate,True,[i],prefill)
            ref_off.append(off[0]);ref_on.append(on[0]);configs.append(cfg);original_same.append(bits(old[0],off[0]))
            js=[0,ROWS[i]//2,ROWS[i]-1] if prefill else [ROWS[i]-1]
            for j in js:
                expected=reference(i,j);at=j if prefill else 0
                ref_errors.append({'sequence':i,'position':LENS[i]-ROWS[i]+j,'off':error(off[0][at],expected),'on':error(on[0][at],expected)})
        rows=[]
        for name,order,relocate,alter in conditions:
            old,_=run(original,False,order,prefill,relocate,alter);off,coff=run(candidate,False,order,prefill,relocate,alter);on,con=run(candidate,True,order,prefill,relocate,alter)
            original_same.extend(bits(a,b) for a,b in zip(old,off));targets=[j for j,i in enumerate(order) if not alter or i==0]
            rows.append({'condition':name,'order':order,'off_config':coff,'on_config':con,'off_exact_bits':[bits(off[j],ref_off[order[j]]) for j in targets],'on_exact_bits':[bits(on[j],ref_on[order[j]]) for j in targets]})
        def total(key):
            z=[b for r in rows for b in r[key]];return {'exact':sum(z),'n':len(z)}
        report['modes'][label]={'single_on_configs':configs,'baseline_preserved':{'exact':sum(original_same),'n':len(original_same)},'off':total('off_exact_bits'),'on':total('on_exact_bits'),'reference':ref_errors,'reference_max_rel_l2':{m:max(x[m]['rel_l2'] for x in ref_errors) for m in ('off','on')},'checks':rows}
        save();print('MODE_DONE',label,json.dumps({k:v for k,v in report['modes'][label].items() if k in ('baseline_preserved','off','on','reference_max_rel_l2')}),flush=True)
report['installed_source_unchanged']=sha(original.__file__)==BASE_SHA
report['pass']=report['installed_source_unchanged'] and all(m['on']['exact']==m['on']['n'] and m['baseline_preserved']['exact']==m['baseline_preserved']['n'] and m['reference_max_rel_l2']['on']<=report['reference_rel_l2_limit'] for m in report['modes'].values())
save();print('MULTIPAGE_PROBE_DONE',report['pass'],flush=True)
