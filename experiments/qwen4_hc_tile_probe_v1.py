"""HC projection tile diagnostics with real locked checkpoint weights.

No model loading, installed source modification, fused arithmetic, or acceptance
of a new runtime path. Compare the existing BI BF16 output byte-for-byte before
measuring any candidate with fixed K-reduction tile size.
"""
import hashlib,json,math,random,statistics,sys
from pathlib import Path

ROWS=(1,2,3,4,17,64,65,128,129,131,194,256,258)
MODULES=(
    ("attn0","model.language_model.layers.0.attn_hyper_connection",True),
    ("mlp37","model.language_model.layers.37.mlp_hyper_connection",True),
    ("final","model.language_model.hyper_connection_mixer",False),
)
SOURCES={
    "vllm/model_executor/determinism/batch_invariant.py":"94d52b1461bfb8982cc9fa7f1b7fb33b5b97cba4d033c52d534a138af79fa85c",
    "vllm/model_executor/determinism/batch_invariant_configs.py":"c76c3f24aaab067a72b869c73e5c767c08418e162508290a41ee79217abc4bb3",
    "vllm/model_executor/layers/linear.py":"086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0",
    "vllm/models/qwen4_exp/nvidia/hyperconnection.py":"32927826670ec210d6fd2c8ed055067cf47b705436ec13109ed238313a217ac9",
    "vllm/models/qwen4_exp/nvidia/ops/hc.py":"9452a8c52ebd90df6b9d5d5287c6c8a0d95e85748493fbf86cdec481aec8c7c4",
}
def config(m,n,w,s=3):
    return dict(BLOCK_SIZE_M=m,BLOCK_SIZE_N=n,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,num_warps=w,num_stages=s)
CONFIGS={
    "reference":config(128,128,8),
    "m16n64w4":config(16,64,4),
    "m16n128w4":config(16,128,4),
    "m32n64w4":config(32,64,4),
    "m32n128w4":config(32,128,4),
    "m64n64w4":config(64,64,4),
    "m64n128w4":config(64,128,4),
}
SEED=202612101
BLOCKS=5
INNER=20
LOCK_SHA="dd307636fa20785c08254f972af829ba0c6849cc64851e7cec7095b3b96f3dde"
REVISION="849378c8db0d4537b7c6731738147378729d8920"
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def layout_indices(m,layout):
    if m not in ROWS or layout not in ("prefix","changed_companions"):raise ValueError("unsupported fixture")
    anchors=list(range(min(m,2)))
    if layout=="prefix":return list(range(m))
    return list(range(max(ROWS),max(ROWS)+m-len(anchors)))+list(reversed(anchors))
def expected_fixtures():
    return [(module+"_"+kind,272 if combined and kind=="down" else 256 if kind=="down" else 8192,
             8192 if kind=="down" else 256) for module,_,combined in MODULES for kind in ("down","up")]
def main():
    import torch
    from safetensors import safe_open
    from vllm.model_executor.determinism import batch_invariant as bi
    from vllm import envs
    dest=Path(sys.argv[1]);assert not dest.exists()
    assert torch.cuda.get_device_capability()==(12,0)
    assert bool(envs.VLLM_BATCH_INVARIANT)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(.06)
    assert torch.cuda.mem_get_info()[0]>=90000*2**20
    base=Path(sys.executable).parent.parent/"lib/python3.13/site-packages"
    assert all(sha(base/r)==h for r,h in SOURCES.items())
    assert Path(bi.__file__).resolve()==(base/"vllm/model_executor/determinism/batch_invariant.py").resolve()
    root=Path("/content/Qwen4-35B-A3B")
    lock_path=Path("/content/g4-restore-stage/g4-sm120-runtime/model-lock.json")
    assert sha(lock_path)==LOCK_SHA
    lock=json.loads(lock_path.read_bytes());assert lock["repo"]=="Qwen/Qwen4-35B-A3B" and lock["revision"]==REVISION
    locked={r["path"]:r for r in lock["files"]}
    for n in ("config.json","model.safetensors.index.json"):
        assert (root/n).stat().st_size==locked[n]["bytes"] and sha(root/n)==locked[n]["sha256"]
    cfg=json.loads((root/"config.json").read_bytes())["text_config"]
    assert (cfg["hidden_size"],cfg["hc_count"],cfg["hc_lowrank"],cfg["num_hidden_layers"],cfg["dtype"])==(2048,4,256,40,"bfloat16")
    index=json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
    D=torch.device("cuda",torch.cuda.current_device());T=torch.bfloat16;SMS=bi.num_compute_units(D.index)
    assert SMS>0
    def weight(name,shape):
        shard=index[name];p=root/shard
        assert shard in locked and p.stat().st_size==locked[shard]["bytes"]
        with safe_open(str(p),framework="pt",device="cpu") as f:w=f.get_tensor(name)
        assert w.shape==shape and w.dtype==T
        return w.to(D).contiguous(),shard
    def digest(t):
        return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    def diff(a,b):
        assert a.shape==b.shape and a.dtype==b.dtype==T
        return int((a.contiguous().view(torch.int16)!=b.contiguous().view(torch.int16)).sum().item())
    def direct(x,w,c):
        m,k=x.shape;n=w.shape[0];assert w.shape[1]==k and x.dtype==w.dtype==T
        b=w.t();out=torch.empty((m,n),device=D,dtype=T)
        grid=(min(SMS,bi.triton.cdiv(m,c["BLOCK_SIZE_M"])*bi.triton.cdiv(n,c["BLOCK_SIZE_N"])),)
        bi.matmul_kernel_persistent[grid](
            x,b,out,None,m,n,k,x.stride(0),x.stride(1),b.stride(0),b.stride(1),
            out.stride(0),out.stride(1),1,NUM_SMS=SMS,A_LARGE=False,B_LARGE=False,C_LARGE=False,HAS_BIAS=False,**c)
        return out
    def timed(x,w,c):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(INNER):y=direct(x,w,c)
        end.record();end.synchronize()
        us=start.elapsed_time(end)*1000/INNER
        assert math.isfinite(us) and us>0
        return us
    rng=random.Random(SEED)
    doc=dict(schema=1,scope="actual HC checkpoint projection weights; synthetic BF16 activations; direct persistent GEMM",
             worker_sha256=sha(__file__),checkpoint_revision=REVISION,model_lock_sha256=LOCK_SHA,
             device=torch.cuda.get_device_name(),capability=[12,0],sm_count=SMS,
             torch=str(torch.__version__),cuda=torch.version.cuda,sources=SOURCES,rows=list(ROWS),
             configs=CONFIGS,seed=SEED,blocks=BLOCKS,inner=INNER,fixtures=[],status="running")
    def save():
        p=dest.with_suffix(".tmp");p.write_text(json.dumps(doc,indent=2,allow_nan=False),encoding="utf8");p.replace(dest)
    save()
    try:
        with torch.inference_mode():
            for module,prefix,combined in MODULES:
                for kind in ("down","up"):
                    if kind=="down":
                        w,shard=weight(prefix+".input_mix_weight_down.weight",(256,8192))
                    else:w,shard=weight(prefix+".input_mix_weight_up.weight",(8192,256))
                    members=[dict(key=prefix+".input_mix_weight_"+kind+".weight",shard=shard,sha256=digest(w))]
                    if kind=="down" and combined:
                        inject,shard=weight(prefix+".block_inject_weight.weight",(4,8192))
                        members.append(dict(key=prefix+".block_inject_weight.weight",shard=shard,sha256=digest(inject)))
                        # Logical merged matrix plus 12 zero padding rows. Actual
                        # model pad storage is not claimed; only a bounded fixture.
                        w=torch.cat((w,inject,torch.zeros((12,8192),dtype=T,device=D))).contiguous()
                        del inject
                    n,k=w.shape
                    assert (module+"_"+kind,n,k) in expected_fixtures()
                    bank=torch.randn((2*max(ROWS),k),device=D,dtype=torch.float32)
                    bank=(bank*torch.exp(torch.linspace(-3,1,bank.shape[0],device=D))[:,None]).to(T).contiguous()
                    anchor=bi.linear_batch_invariant(bank[:1],w)
                    anchor2=bi.linear_batch_invariant(bank[1:2],w)
                    singleton=torch.cat((anchor,anchor2))
                    item=dict(name=module+"_"+kind,n=n,k=k,weights=members,weight_sha256=digest(w),
                              input_bank_sha256=digest(bank),results=[])
                    doc["fixtures"].append(item)
                    for m in ROWS:
                        actual=bi._get_matmul_config(m,n,k,T,CONFIGS["reference"])
                        assert actual==CONFIGS["reference"],(m,n,k,actual)
                        cases={name:[] for name in CONFIGS};refs=[]
                        for layout in ("prefix","changed_companions"):
                            ids=layout_indices(m,layout);x=bank[ids].contiguous()
                            ref=bi.linear_batch_invariant(x,w)
                            refsha=digest(ref)
                            selected=ref[[ids.index(a) for a in range(min(m,2))]].contiguous()
                            refdiff=diff(selected,singleton[:min(m,2)])
                            assert bool(torch.isfinite(ref).all())
                            refs.append(dict(layout=layout,sha256=refsha,singleton_diff=refdiff))
                            for name,c in CONFIGS.items():
                                y=direct(x,w,c)
                                dd=diff(y,ref);ydigest=digest(y)
                                anchors=y[[ids.index(a) for a in range(min(m,2))]].contiguous()
                                sd=diff(anchors,singleton[:min(m,2)])
                                finite=bool(torch.isfinite(y).all())
                                cases[name].append(dict(layout=layout,sha256=ydigest,different_elements=dd,singleton_diff=sd,finite=finite))
                        assert all(x["different_elements"]==0 and x["finite"] for x in cases["reference"])
                        reference_invariant=all(x["singleton_diff"]==0 for x in refs)
                        eligible=[name for name,x in cases.items() if reference_invariant and all(
                            y["different_elements"]==y["singleton_diff"]==0 and y["finite"] for y in x)]
                        observations={name:[] for name in CONFIGS}
                        x=bank[:m].contiguous()
                        for name in eligible:
                            for _ in range(3):direct(x,w,CONFIGS[name])
                        torch.cuda.synchronize()
                        orders=[]
                        for i in range(BLOCKS):
                            order=list(eligible);rng.shuffle(order);orders.append(order)
                            for name in order:observations[name].append(timed(x,w,CONFIGS[name]))
                        item["results"].append(dict(m=m,reference_config=actual,reference_layouts=refs,
                            reference_invariant=reference_invariant,candidates={name:dict(layouts=cases[name],
                                timings_us=observations[name]) for name in CONFIGS},timing_orders=orders))
                        save()
                        print("HC_TILE_ROW",item["name"],m,"exact",len(eligible),"/",len(CONFIGS),flush=True)
                    del w,bank,singleton
                    print("HC_TILE_FIXTURE_DONE",item["name"],flush=True)
        assert len(doc["fixtures"])==6 and all(len(x["results"])==len(ROWS) for x in doc["fixtures"])
        doc["installed_source_unchanged"]=all(sha(base/r)==h for r,h in SOURCES.items())
        assert doc["installed_source_unchanged"]
        doc["status"]="completed"
    except Exception as e:
        doc["status"]="error";doc["error_type"]=type(e).__name__;raise
    finally:save()
    print("HC_TILE_DONE",len(doc["fixtures"]),len(ROWS),flush=True)
if __name__=="__main__":main()
