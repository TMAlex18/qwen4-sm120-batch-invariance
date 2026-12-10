"""Verify finite cutoff recovery and strict error behavior with actual Graphs."""
import argparse,hashlib,importlib.util,json,os,subprocess,sys
from pathlib import Path
import qsa_threshold_gpu_smoke_v1 as old
SAFE_SHA="a39429d1d0ab3909054378429fd3f3df44e2caf41e7c887931891a6d431e838b"
SMOKE_SHA="3f7e480a45f129b400733947f58c598451f6598a3c8447fb4c73acc6f0b0d433"
PAGED_SHA="aaf7627c27d20b51cbcdf8426b3e7230ef57162d5762746ba08e07bbffcefff9"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_safe(p):
    assert sha(p)==SAFE_SHA
    s=importlib.util.spec_from_file_location("threshold_safe_probe",p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def negative_child(path,mode):
    import torch
    safe=load_safe(path)
    x=torch.ones((1,544),device="cuda",dtype=torch.float32)
    v=torch.tensor([544],device="cuda",dtype=torch.int32)
    o=torch.empty((1,512),device="cuda",dtype=torch.int32)
    cut=torch.zeros((1,),device="cuda")
    if mode=="graph":
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):s=safe.strict_select(x,v,o,cut)
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):s=safe.strict_select(x,v,o,cut)
        torch.cuda.synchronize()
        print("NEGATIVE_CAPTURE_READY",flush=True)
    print("NEGATIVE_BEGIN",mode,flush=True)
    x[0,0]=float("nan");torch.cuda.synchronize()
    try:
        if mode=="graph":g.replay()
        else:s=safe.strict_select(x,v,o,cut)
        torch.cuda.synchronize()
    except RuntimeError as e:
        if "device-side assert" in str(e).lower() or "device side assert" in str(e).lower():
            print("NEGATIVE_EXPECTED_DEVICE_ASSERT",mode,flush=True);os._exit(23)
        raise
    print("NEGATIVE_UNEXPECTED_SUCCESS",flush=True);os._exit(24)
def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("safe",type=Path);a=p.parse_args()
    assert not a.output.exists() and sha(old.__file__)==SMOKE_SHA
    assert sha(Path("/content/qwen4-tools/baseline/qsa-threshold-paged-probe-v1/report.json"))==PAGED_SHA
    import torch
    safe=load_safe(a.safe)
    assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.mem_get_info()[0]>=90000*2**20
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.04)
    doc=dict(schema=1,status="running",worker_sha256=sha(__file__),safe_sha256=SAFE_SHA,smoke_worker_sha256=SMOKE_SHA,
             prior_paged_sha256=PAGED_SHA,device=torch.cuda.get_device_name(),capability=[12,0],eager=[],graphs=[],invalid=None,negative_children=[])
    def save():
        f=a.output.with_suffix(".tmp");f.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8");f.replace(a.output)
    def tensors(vals,ds):
        x=torch.tensor(vals,device="cuda",dtype=torch.float32)
        v=torch.tensor([n for n,_ in ds],device="cuda",dtype=torch.int32)
        o=torch.empty((len(vals),512),device="cuda",dtype=torch.int32)
        return x,v,o
    def measure(vals,ds,o,status,forced):
        torch.cuda.synchronize()
        wanted=[old.oracle(x,n) for x,(n,_) in zip(vals,ds)]
        got=o.cpu().tolist();st=status.cpu().tolist()
        expected_status=[2 if forced and n>512 else 1 for n,_ in ds]
        return dict(rows=len(vals),input_sha256=old.digest_rows(vals,"f"),oracle_sha256=old.digest_rows(wanted,"i"),
            output_sha256=old.digest_rows(got,"i"),exact_rows=sum(x==y for x,y in zip(got,wanted)),status=st,expected_status=expected_status,
            exact_status=all(s==t if forced else s in (1,2) and (n>512 or s==1) for s,t,(n,_) in zip(st,expected_status,ds)))
    save()
    try:
        with torch.inference_mode():
            for width,ds,vals in old.cases():
                x,v,o=tensors(vals,ds)
                status=safe.strict_select(x,v,o)
                normal=measure(vals,ds,o,status,False)
                cut=torch.full((len(ds),),float("nan"),device="cuda")
                status=safe.strict_select(x,v,o,cut)
                forced=measure(vals,ds,o,status,True)
                doc["eager"].append(dict(width=width,normal=normal,forced=forced));save()
                print("TOPK_SAFE_EAGER",width,normal["exact_rows"],forced["exact_rows"],flush=True)
            ds,vals,cuts=old.malformed()
            x=torch.tensor(vals,device="cuda",dtype=torch.float32);v=torch.tensor([i[1] for i in ds],device="cuda",dtype=torch.int32)
            o=torch.empty((len(ds),512),device="cuda",dtype=torch.int32)
            st=safe.select_with_status(x,v,o,torch.tensor(cuts,device="cuda",dtype=torch.float32))
            torch.cuda.synchronize()
            wanted=[old.oracle(x,ds[i][1]) for i,x in enumerate(vals[:4])]+[[-1]*512 for _ in range(4)]
            actual=o.cpu().tolist()
            doc["invalid"]=dict(names=[i[0] for i in ds],status=st.cpu().tolist(),expected_sha256=old.digest_rows(wanted,"i"),
                output_sha256=old.digest_rows(actual,"i"),exact_rows=sum(x==y for x,y in zip(wanted,actual)))
            save()
            for width in old.GRAPH_WIDTHS:
                for m in old.GRAPH_ROWS:
                    ds,vals=old.graph_case(width,m,0);x,v,o=tensors(vals,ds)
                    cut=torch.full((m,),float("nan"),device="cuda")
                    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(3):st=safe.strict_select(x,v,o,cut)
                    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize();del st
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):st=safe.strict_select(x,v,o,cut)
                    ptr=(o.data_ptr(),st.data_ptr());events=[]
                    for r in range(old.REPLAYS):
                        ds,vals=old.graph_case(width,m,r)
                        x.copy_(torch.tensor(vals,device="cuda",dtype=torch.float32));v.copy_(torch.tensor([n for n,_ in ds],device="cuda",dtype=torch.int32))
                        g.replay();torch.cuda.synchronize();assert ptr==(o.data_ptr(),st.data_ptr())
                        events.append(dict(replay=r,**measure(vals,ds,o,st,True)))
                    doc["graphs"].append(dict(width=width,rows=m,captured=True,stable_output=True,replays=events));save()
                    print("TOPK_SAFE_GRAPH",width,m,sum(e["exact_rows"] for e in events),flush=True)
                    del g,st,x,v,o,cut,side
        # Separate disposable CUDA contexts; retain actual process result.
        for mode in ("eager","graph"):
            r=subprocess.run([sys.executable,__file__,"--negative-child",str(a.safe),mode],capture_output=True,text=True,timeout=90)
            lines=r.stdout.splitlines();doc["negative_children"].append(dict(mode=mode,returncode=r.returncode,stdout=lines,
                expected_error_marker=("NEGATIVE_EXPECTED_DEVICE_ASSERT "+mode in lines),stderr_contains_device_assert="assert" in r.stderr.lower()))
            save()
        doc["status"]="completed"
    except Exception as e:
        doc["status"]="error";doc["error_type"]=type(e).__name__;raise
    finally:save()
    print("TOPK_SAFE_DONE",flush=True)
if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--negative-child":negative_child(Path(sys.argv[2]),sys.argv[3])
    else:main()
