"""Exhaustive sampled-input down-projection equivalence plus real small-width graph replay."""
import hashlib,json,sys
from pathlib import Path
import qwen4_hc_tile_probe_v1 as prior

PRIOR_WORKER_SHA="4bc227bbfb510c9200f866bd5328ca882e565dab62dc4138e739859439bfda74"
PRIOR_REPORT_SHA="73146c1b5a8fbaa7592586e2d40d8c699bcbbfa1ef8be362030ff40661cecf4c"
ROWS=tuple(range(1,259))
WIDTHS=(1,2,3,4)
REPLAYS=5
SEED=202612102
CANDIDATE=prior.config(16,64,4)
REFERENCE=prior.CONFIGS["reference"]

def indices(m,layout):
    if m not in ROWS or layout not in ("prefix","changed_companions"):raise ValueError("fixture")
    a=list(range(min(m,2)))
    return list(range(m)) if layout=="prefix" else list(range(258,258+m-len(a)))+list(reversed(a))
def sha(p):return prior.sha(p)
def main():
    import torch
    from safetensors import safe_open
    from vllm.model_executor.determinism import batch_invariant as bi
    from vllm import envs
    out=Path(sys.argv[1]);assert not out.exists()
    assert sha(prior.__file__)==PRIOR_WORKER_SHA
    old=Path("/content/qwen4-tools/baseline/qwen4-hc-tile-probe-v1/report.json")
    assert sha(old)==PRIOR_REPORT_SHA
    old=json.loads(old.read_bytes());assert old["status"]=="completed"
    assert torch.cuda.get_device_capability()==(12,0) and bool(envs.VLLM_BATCH_INVARIANT)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(SEED)
    assert torch.cuda.mem_get_info()[0]>=90000*2**20
    torch.cuda.set_per_process_memory_fraction(.06)
    base=Path(sys.executable).parent.parent/"lib/python3.13/site-packages"
    assert all(sha(base/r)==h for r,h in prior.SOURCES.items())
    root=Path("/content/Qwen4-35B-A3B");lock_path=Path("/content/g4-restore-stage/g4-sm120-runtime/model-lock.json")
    assert sha(lock_path)==prior.LOCK_SHA
    lock=json.loads(lock_path.read_bytes());assert lock["revision"]==prior.REVISION
    files={x["path"]:x for x in lock["files"]}
    for n in ("config.json","model.safetensors.index.json"):
        assert sha(root/n)==files[n]["sha256"]
    cfg=json.loads((root/"config.json").read_bytes())["text_config"]
    assert (cfg["hidden_size"],cfg["hc_count"],cfg["hc_lowrank"],cfg["dtype"])==(2048,4,256,"bfloat16")
    index=json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
    device=torch.device("cuda",torch.cuda.current_device());dtype=torch.bfloat16;sms=bi.num_compute_units(device.index)
    def weight(key,shape):
        p=root/index[key];assert p.stat().st_size==files[index[key]]["bytes"]
        with safe_open(str(p),framework="pt",device="cpu") as f:w=f.get_tensor(key)
        assert w.shape==shape and w.dtype==dtype
        return w.to(device).contiguous()
    def digest(t):return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    def diff(a,b):
        assert a.shape==b.shape and a.dtype==b.dtype==dtype
        return int((a.contiguous().view(torch.int16)!=b.contiguous().view(torch.int16)).sum().item())
    def candidate(x,w):
        m,k=x.shape;n=w.shape[0];assert 1<=m<=258 and (n,k) in ((272,8192),(256,8192))
        assert x.dtype==w.dtype==dtype and x.is_contiguous() and w.is_contiguous()
        b=w.t();y=torch.empty((m,n),device=device,dtype=dtype)
        grid=(min(sms,bi.triton.cdiv(m,CANDIDATE["BLOCK_SIZE_M"])*bi.triton.cdiv(n,CANDIDATE["BLOCK_SIZE_N"])),)
        bi.matmul_kernel_persistent[grid](x,b,y,None,m,n,k,x.stride(0),x.stride(1),b.stride(0),b.stride(1),
            y.stride(0),y.stride(1),1,NUM_SMS=sms,A_LARGE=False,B_LARGE=False,C_LARGE=False,HAS_BIAS=False,**CANDIDATE)
        return y
    def comparison(x,ref,y):
        return dict(input_sha256=digest(x),reference_sha256=digest(ref),candidate_sha256=digest(y),
            different_elements=diff(ref,y),finite=bool(torch.isfinite(ref).all() and torch.isfinite(y).all()))
    d=dict(schema=1,status="running",worker_sha256=sha(__file__),prior_report_sha256=PRIOR_REPORT_SHA,
        prior_worker_sha256=PRIOR_WORKER_SHA,checkpoint_revision=prior.REVISION,model_lock_sha256=prior.LOCK_SHA,
        device=torch.cuda.get_device_name(),capability=[12,0],sm_count=sms,sources=prior.SOURCES,
        reference_config=REFERENCE,candidate_config=CANDIDATE,seed=SEED,fixtures=[])
    def save():
        p=out.with_suffix(".tmp");p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding="utf8");p.replace(out)
    save()
    try:
        with torch.inference_mode():
            for module,prefix,combined in prior.MODULES:
                name=module+"_down"
                w=weight(prefix+".input_mix_weight_down.weight",(256,8192))
                if combined:
                    inj=weight(prefix+".block_inject_weight.weight",(4,8192))
                    w=torch.cat((w,inj,torch.zeros((12,8192),dtype=dtype,device=device))).contiguous()
                    del inj
                n,k=w.shape;old_fixture=next(f for f in old["fixtures"] if f["name"]==name)
                assert digest(w)==old_fixture["weight_sha256"]
                bank=(torch.randn((516,k),device=device,dtype=torch.float32)*
                      torch.exp(torch.linspace(-4,2,516,device=device))[:,None]).to(dtype).contiguous()
                anchors=torch.cat([bi.linear_batch_invariant(bank[i:i+1],w) for i in range(2)])
                f=dict(name=name,n=n,k=k,weight_sha256=digest(w),input_bank_sha256=digest(bank),eager=[],graphs=[])
                d["fixtures"].append(f)
                for m in ROWS:
                    assert bi._get_matmul_config(m,n,k,dtype,REFERENCE)==REFERENCE
                    for layout in ("prefix","changed_companions"):
                        ids=indices(m,layout);x=bank[ids].contiguous()
                        ref=bi.linear_batch_invariant(x,w);y=candidate(x,w)
                        loc=[ids.index(i) for i in range(min(m,2))]
                        f["eager"].append(dict(m=m,layout=layout,**comparison(x,ref,y),
                            reference_anchor_diff=diff(ref[loc],anchors[:len(loc)]),
                            candidate_anchor_diff=diff(y[loc],anchors[:len(loc)])))
                    if m%32==0 or m==258:save();print("HC_DOWN_EAGER",name,m,258,flush=True)
                for m in WIDTHS:
                    static=bank[:m].clone().contiguous()
                    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(3):warm=candidate(static,w)
                    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize();del warm
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):y=candidate(static,w)
                    ptr=y.data_ptr();replays=[]
                    for i in range(REPLAYS):
                        static.copy_(bank[16+i*8:16+i*8+m]);ref=bi.linear_batch_invariant(static,w)
                        torch.cuda.synchronize();graph.replay();torch.cuda.synchronize()
                        assert y.data_ptr()==ptr
                        replays.append(dict(replay=i,**comparison(static,ref,y)))
                    f["graphs"].append(dict(width=m,captured=True,stable_output=True,replays=replays))
                    del graph,y,static,side,ref
                    print("HC_DOWN_GRAPH",name,m,REPLAYS,flush=True)
                save();del w,bank,anchors
            d["installed_source_unchanged"]=all(sha(base/r)==h for r,h in prior.SOURCES.items())
            assert d["installed_source_unchanged"]
            d["status"]="completed"
    except Exception as e:
        d["status"]="error";d["error_type"]=type(e).__name__;raise
    finally:save()
    print("HC_DOWN_DONE",len(d["fixtures"]),flush=True)
if __name__=="__main__":main()
