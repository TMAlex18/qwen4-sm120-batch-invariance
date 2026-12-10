"""Measure synthetic BF16 QSA call latency, workspace cost and repeatability.

Only synthetic Q/K/V inputs are used. No checkpoint or installed source is changed.
"""
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

import torch
from vllm import envs
from vllm.models.qwen4_exp.nvidia.ops import qsa as original

BASE_SHA = 'afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4'
CANDIDATE_SHA = '14dabc0b04a4a99c3b0fb57b0ecfa275e28246869fd7b626b7bb533f06229d6b'
sha = lambda p: hashlib.file_digest(Path(p).open('rb'), 'sha256').hexdigest()
candidate_path, report_path = map(Path, sys.argv[1:3])
assert not report_path.exists() and sha(original.__file__) == BASE_SHA and sha(candidate_path) == CANDIDATE_SHA
assert torch.cuda.get_device_capability() == (12, 0)
spec = importlib.util.spec_from_file_location('qsa_cost_candidate', candidate_path)
candidate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = candidate
spec.loader.exec_module(candidate)
torch.manual_seed(20261205)
torch.backends.cuda.matmul.allow_tf32 = False
D, T = 'cuda', torch.bfloat16
PAGE, H, KV, DIM, RATIO, TOPK = 1088, 16, 2, 256, 4, 512

def rand(shape):
    return (torch.randn(shape, device=D, dtype=torch.float32) * .5).to(T)

def bits(a,b):
    return a.shape == b.shape and a.dtype == b.dtype == T and bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))

def ix(v, dtype=torch.int32):
    return torch.tensor(v, device=D, dtype=dtype)

def make_context(length):
    pages = math.ceil(length/PAGE)
    k = rand((4*pages, PAGE, KV, DIM)); v = rand(k.shape)
    table = [[i*pages+j for j in range(pages)] for i in range(4)]
    # Fixed per-request query values, suffix aligned across tested row counts.
    q = rand((4, min(length,64), H, DIM)); gate = rand(q.shape)
    return k,v,table,q,gate

def make_input(ctx, length, total_rows, prefill):
    k,v,table,qs,gs = ctx
    nr = min(4,total_rows)
    counts = [total_rows//nr + int(i < total_rows%nr) for i in range(nr)]
    assert all(0 < n <= qs.shape[1] for n in counts)
    q=[];g=[];pos=[];req=[];sel=[]
    for i,n in enumerate(counts):
        q.append(qs[i,-n:]);g.append(gs[i,-n:]);req.extend([i]*n)
        for p in range(length-n,length):
            pos.append(p);visible=(p+1)//RATIO;count=min(visible,TOPK)
            ids=[j*visible//count for j in range(count)] if count else []
            sel.append(ids+[-1]*(TOPK-len(ids)))
    return (torch.cat(q),k,v,ix(sel),ix(table[:nr]),ix(req),prefill), dict(output_gate=torch.cat(g),positions=ix(pos,torch.int64),compress_ratio=RATIO), counts[0]-1

def call(mod, data, bi):
    envs.VLLM_BATCH_INVARIANT=bi
    args,kw,_=data
    return mod.qsa_sparse_paged_attention(*args,**kw)

def samples(data, bi, repetitions=15):
    envs.VLLM_BATCH_INVARIANT=bi
    args,kw,_=data
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        candidate.qsa_sparse_paged_attention(*args,**kw)
    end.record();end.synchronize()
    return start.elapsed_time(end)*1000/repetitions

def allocation(data,bi):
    torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    o=call(candidate,data,bi);torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()-before
    del o
    return int(peak)

report={'device':torch.cuda.get_device_name(),'source_sha256':BASE_SHA,'candidate_sha256':CANDIDATE_SHA,'probe_sha256':sha(__file__),'cache_dtype':'bfloat16','page_size':PAGE,'head_dim':DIM,'q_heads':H,'kv_heads':KV,'compression_ratio':RATIO,'topk_blocks':TOPK,'timing':'CUDA event elapsed time per call, 5 alternating paired groups x 15 calls, prebuilt input, excludes JIT warmup; includes output/workspace allocation and Python launch gaps','rows':[]}
def save():
    p=report_path.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,allow_nan=False));p.replace(report_path)

with torch.inference_mode():
    for length in (63,1089,4097):
        ctx=make_context(length)
        for prefill in (True,False):
            ref_data=make_input(ctx,length,1,prefill);ref_on=call(candidate,ref_data,True);torch.cuda.synchronize()
            counts=(1,4,32,128,256) if prefill and length>63 else (1,4,32,128) if prefill else (1,2,4)
            for rows in counts:
                data=make_input(ctx,length,rows,prefill);_,_,target=data
                base=call(original,data,False);off=call(candidate,data,False);on=call(candidate,data,True);torch.cuda.synchronize()
                exact_off=bits(base,off);exact_repeat=bits(on,call(candidate,data,True));exact_target=bits(on[target:target+1],ref_on)
                finite=bool(torch.isfinite(on).all()) and bool(torch.isfinite(off).all())
                drift=float(torch.linalg.vector_norm(on.float()-off.float())/torch.linalg.vector_norm(off.float()).clamp_min(1e-12))
                for bi in (False,True):
                    for _ in range(5):call(candidate,data,bi)
                torch.cuda.synchronize();timings={False:[],True:[]}
                for i in range(5):
                    for bi in ((False,True) if i%2==0 else (True,False)):
                        timings[bi].append(samples(data,bi))
                off_us=statistics.median(timings[False]);on_us=statistics.median(timings[True])
                item={'context':length,'mode':'prefill_config' if prefill else 'decode_config','query_rows':rows,'off_matches_original':exact_off,'on_repeat_exact':exact_repeat,'on_target_matches_single':exact_target,'finite':finite,'on_off_relative_l2':drift,'off_us':off_us,'on_us':on_us,'on_over_off':on_us/off_us,'off_samples_us':timings[False],'on_samples_us':timings[True],'off_peak_increment_bytes':allocation(data,False),'on_peak_increment_bytes':allocation(data,True)}
                report['rows'].append(item);save()
                print('COST_ROW',json.dumps({k:v for k,v in item.items() if not k.endswith('samples_us')}),flush=True)
                del base,off,on,data
            del ref_on,ref_data
        del ctx
report['installed_source_unchanged']=sha(original.__file__)==BASE_SHA
report['pass']=report['installed_source_unchanged'] and all(x['off_matches_original'] and x['on_repeat_exact'] and x['on_target_matches_single'] and x['finite'] for x in report['rows'])
save();print('COST_DONE',len(report['rows']),report['pass'],flush=True)
