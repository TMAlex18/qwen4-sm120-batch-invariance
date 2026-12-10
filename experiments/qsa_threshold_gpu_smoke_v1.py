"""Isolated GPU smoke of certified threshold compaction, not a serving path."""
import argparse,hashlib,json,random,struct,sys
from pathlib import Path

SEED=202612104
WIDTHS=(1,271,272,511,512,513,544,816,1088,1360,2048,2176,4096,4352,4896)
PATTERNS=("unique","quantized","equal","signed_zero","extremes","near_tie","random")
GRAPH_WIDTHS=(544,2176,4896)
GRAPH_ROWS=(1,2,3,4)
REPLAYS=3
K=512
PROBE_SHA="e085aeb436a2d5fa109e0f7be37d16f4ba54dec7109dbb0a449ade003f3a69b2"
REF_SHA="416195a87cfedb644a31287c77e20473c174ffffb01038e4f1757166274b6415"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def f32(x):return struct.unpack("<f",struct.pack("<f",x))[0]
def scores(pattern,n,rng):
    if pattern=="unique":return [f32(i-n/2) for i in rng.sample(range(n),n)]
    if pattern=="quantized":return [f32(rng.randint(-8,8)/8) for _ in range(n)]
    if pattern=="equal":return [f32(-.125)]*n
    if pattern=="signed_zero":return [-0.0 if i%2 else 0.0 for i in range(n)]
    if pattern=="extremes":
        vals=[-f32(3.4028234663852886e38),-1.,-f32(2**-149),-0.,0.,f32(2**-149),1.,f32(3.4028234663852886e38)]
        return [rng.choice(vals) for _ in range(n)]
    if pattern=="near_tie":return [f32(1+rng.randint(-4,4)*2**-23) for _ in range(n)]
    return [f32(rng.uniform(-16,16)) for _ in range(n)]
def row(w,v,pattern,seed):
    a=scores(pattern,v,random.Random(seed))
    tail=[(float("nan"),float("inf"),-float("inf"),f32(3.4028234663852886e38))[i%4] for i in range(w-v)]
    return a+tail
def oracle(a,v):
    ids=sorted(sorted(range(v),key=lambda i:(-a[i],i))[:K])
    return ids+[-1]*(K-len(ids))
def digest_rows(a,fmt):
    h=hashlib.sha256()
    for r in a:h.update(struct.pack("<"+fmt*len(r),*r))
    return h.hexdigest()
def cases():
    for i,w in enumerate(WIDTHS):
        descriptors=[(v,p) for v in sorted({0,1,min(w,511),min(w,512),min(w,513),w}) for p in PATTERNS]
        a=[row(w,v,p,SEED+1000*i+j) for j,(v,p) in enumerate(descriptors)]
        yield w,descriptors,a
def graph_case(w,m,r):
    desc=[(w if i==0 else (min(w,513) if (i+r)%2 else min(w,511)),PATTERNS[(i+r+1)%len(PATTERNS)]) for i in range(m)]
    return desc,[row(w,v,p,SEED+100000*w+100*m+10*r+i) for i,(v,p) in enumerate(desc)]
def malformed():
    w=544
    desc=[("cutoff_low",w),("cutoff_high",w),("cutoff_nan",w),("cutoff_inf",w),
          ("valid_nan",w),("valid_inf",w),("negative_visible",-1),("excess_visible",w+1)]
    a=[scores("unique",w,random.Random(SEED+i)) for i in range(len(desc))]
    a[4][0]=float("nan");a[5][0]=float("inf")
    cut=[-10000.,10000.,float("nan"),float("inf"),0.,0.,0.,0.]
    return desc,a,cut
def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("probe",type=Path);p.add_argument("reference",type=Path);arg=p.parse_args()
    assert not arg.output.exists() and sha(arg.probe)==PROBE_SHA and sha(arg.reference)==REF_SHA
    import importlib.util
    import torch
    def load_module(n,p):
        s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
    probe=load_module("threshold_probe_isolated",arg.probe);ref=load_module("canonical_reference_isolated",arg.reference)
    assert torch.cuda.get_device_capability()==(12,0)
    assert torch.cuda.mem_get_info()[0]>=90000*2**20
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.035)
    doc=dict(schema=1,scope="synthetic finite-FP32 threshold certificate smoke; no actual paged scorer or performance",
        worker_sha256=sha(__file__),probe_sha256=PROBE_SHA,reference_sha256=REF_SHA,
        device=torch.cuda.get_device_name(),capability=[12,0],torch=str(torch.__version__),cuda=torch.version.cuda,
        seed=SEED,status="running",eager=[],graphs=[],malformed=None)
    def save():
        t=arg.output.with_suffix(".tmp");t.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8");t.replace(arg.output)
    def tensors(a,desc):
        x=torch.tensor(a,device="cuda",dtype=torch.float32)
        v=torch.tensor([d[0] for d in desc],device="cuda",dtype=torch.int32)
        o=torch.empty((len(a),K),device="cuda",dtype=torch.int32)
        return x,v,o
    def measure(a,desc,x,v,o,status):
        expected=[oracle(t,n) for t,(n,_) in zip(a,desc)]
        old=torch.empty_like(o);ref.canonical_qsa_topk(x,v,old)
        torch.cuda.synchronize()
        got=o.cpu().tolist();baseline=old.cpu().tolist();cert=status.cpu().tolist()
        return dict(input_sha256=digest_rows(a,"f"),oracle_sha256=digest_rows(expected,"i"),
            reference_sha256=digest_rows(baseline,"i"),candidate_sha256=digest_rows(got,"i"),
            rows=len(a),status=cert,reference_exact=sum(i==j for i,j in zip(expected,baseline)),
            candidate_exact=sum(i==j for i,j in zip(expected,got)),
            candidate_reference_exact=sum(i==j for i,j in zip(baseline,got)),
            failed_rows=[i for i,(g,e,b,s) in enumerate(zip(got,expected,baseline,cert)) if g!=e or b!=e or s!=1])
    save()
    try:
        with torch.inference_mode():
            for w,desc,a in cases():
                x,v,o=tensors(a,desc);s=probe.threshold_probe(x,v,o)
                m=measure(a,desc,x,v,o,s)
                doc["eager"].append(dict(width=w,**m));save()
                print("TOPK_EAGER",w,m["candidate_exact"],m["rows"],len(m["failed_rows"]),flush=True)
            desc,a,cut=malformed()
            x=torch.tensor(a,device="cuda",dtype=torch.float32);v=torch.tensor([i[1] for i in desc],device="cuda",dtype=torch.int32)
            o=torch.full((len(a),K),999,device="cuda",dtype=torch.int32)
            s=probe.compact_with_cutoff(x,v,o,torch.tensor(cut,device="cuda",dtype=torch.float32))
            torch.cuda.synchronize()
            doc["malformed"]=dict(names=[i[0] for i in desc],status=s.cpu().tolist(),all_minus_one=(o==-1).all(dim=1).cpu().tolist())
            save()
            for w in GRAPH_WIDTHS:
                for m in GRAPH_ROWS:
                    desc,a=graph_case(w,m,0);x,v,o=tensors(a,desc)
                    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(3):s=probe.threshold_probe(x,v,o)
                    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize();del s
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):s=probe.threshold_probe(x,v,o)
                    ptr=(o.data_ptr(),s.data_ptr());events=[]
                    for r in range(REPLAYS):
                        desc,a=graph_case(w,m,r)
                        x.copy_(torch.tensor(a,dtype=torch.float32,device="cuda"))
                        v.copy_(torch.tensor([i[0] for i in desc],dtype=torch.int32,device="cuda"))
                        g.replay();torch.cuda.synchronize();assert ptr==(o.data_ptr(),s.data_ptr())
                        events.append(dict(replay=r,**measure(a,desc,x,v,o,s)))
                    doc["graphs"].append(dict(width=w,rows=m,captured=True,stable_output=True,replays=events));save()
                    print("TOPK_GRAPH",w,m,sum(x["candidate_exact"] for x in events),m*REPLAYS,flush=True)
                    del g,s,o,x,v,side
        doc["status"]="completed"
    except Exception as e:
        doc["status"]="error";doc["error_type"]=type(e).__name__;raise
    finally:save()
    print("TOPK_SMOKE_DONE",flush=True)
if __name__=="__main__":main()
