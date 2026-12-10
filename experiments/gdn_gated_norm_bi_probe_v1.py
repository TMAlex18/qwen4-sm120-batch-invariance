"""Synthetic gated RMSNorm dispatch probe with actual checkpoint norm weights.

Compares the installed custom op, fixed one-row and four-row tiling against
singleton references. No installed runtime modifications.
"""
import hashlib,json,sys
from pathlib import Path
import torch
from safetensors import safe_open
from vllm.model_executor.layers import layernorm as ln
from vllm.third_party.flash_linear_attention.ops import layernorm_guard as guard
from vllm.triton_utils import triton
from vllm.utils.platform_utils import num_compute_units

dest=Path(sys.argv[1]);assert not dest.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(guard.__file__)=="64ffce7f1f394b6fedabbca74d5dbca7b7b20c6af5d7a3988120764d5234d0de"
assert sha(ln.__file__)=="4665111402aa69bb0cf1152ab6b4c2225d985c62a3f72316c0fc4d67e2ad7154"
assert torch.cuda.get_device_capability()==(12,0)
torch.cuda.set_per_process_memory_fraction(.025)
torch.manual_seed(20261210);torch.backends.cuda.matmul.allow_tf32=False
D=torch.device("cuda",torch.cuda.current_device());T=torch.bfloat16
N=128;H=32;B=256;EPS=1e-6
root=Path("/content/Qwen4-35B-A3B")
idx=json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
cfg=json.loads((root/"config.json").read_bytes())["text_config"]
assert cfg["output_gate_type"]=="sigmoid" and cfg["rms_norm_eps"]==EPS
weights={}
for layer in (12,37):
 key=f"model.language_model.layers.{layer}.linear_attn.norm.weight"
 with safe_open(str(root/idx[key]),framework="pt",device="cpu") as f:
    w=f.get_tensor(key)
 assert w.shape==(N,) and w.dtype in (T,torch.float32)
 weights[layer]=w.to(D).contiguous()
def fingerprint(t):
 return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
def bits(a,b):
 return a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
def metric(a,b):
 assert a.shape==b.shape and a.dtype==b.dtype
 neq=a.contiguous().view(torch.int16)!=b.contiguous().view(torch.int16)
 d=(a.float()-b.float()).abs()
 return dict(exact=bool(bits(a,b)),different_elements=int(neq.sum()),
             total_elements=a.numel(),max_abs=float(d.max()),
             different_tokens=int(neq.reshape(a.shape[0],-1).any(-1).sum()),
             finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()))
def rand(shape):
 return torch.randn(shape,device=D,dtype=torch.float32).to(T)
def fixed(x,z,w,rows):
 shape=x.shape
 x=x.reshape(-1,N).contiguous();z=z.reshape(-1,N).contiguous()
 out=torch.empty_like(x);rstd=torch.empty((x.shape[0],),dtype=torch.float32,device=D)
 guard.layer_norm_fwd_kernel[(triton.cdiv(x.shape[0],rows),1)](
   x,out,w,None,z,None,rstd,x.stride(0),out.stride(0),z.stride(0),N,
   x.shape[0],N,EPS,BLOCK_N=N,ROWS_PER_BLOCK=rows,HAS_BIAS=False,HAS_Z=True,
   NORM_BEFORE_GATE=True,IS_RMS_NORM=True,ACTIVATION="sigmoid",num_warps=1)
 return out.reshape(shape),rstd.reshape(shape[:-1])
def orig(x,z,w):
 return torch.ops.vllm.fla_rms_norm_gated(x,z,w,EPS,None,True,"sigmoid")
def pack(z):
 # Match the real non-interleaved packed QKVZ gate stride.
 p=torch.empty((z.shape[0],12288),dtype=T,device=D)
 p[:,-4096:].copy_(z.flatten(1))
 return p[:,-4096:].reshape(z.shape)
def ref(x,z,w):
 y=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+EPS)
 return (y*w.float()*torch.sigmoid(z.float())).to(T)
doc=dict(scope="actual checkpoint norm weights, synthetic x/z; installed FLA op vs fixed tiling",
 device=torch.cuda.get_device_name(),capability=[12,0],sm_count=num_compute_units(D.index),
 sources={guard.__name__:sha(guard.__file__),ln.__name__:sha(ln.__file__)},
 probe_sha256=sha(__file__),fixture=dict(seed=20261210,heads=H,dim=N,tokens=B,eps=EPS,activation="sigmoid"),
 weights={str(k):dict(dtype=str(w.dtype),sha256=fingerprint(w)) for k,w in weights.items()},
 rows=[],reference=[],direct_controls=[],pass_gate=False)
def save():
 p=dest.with_suffix(".tmp");p.write_text(json.dumps(doc,indent=2,allow_nan=False));p.replace(dest)
try:
 with torch.inference_mode():
    x=(rand((B,H,N)).float()*torch.exp(torch.linspace(-4,1,B,device=D))[:,None,None]).to(T)
    z=(rand((B,H,N)).float()*3).to(T)
    for layer,w in weights.items():
        y0=torch.cat([orig(x[i:i+1],pack(z[i:i+1]),w) for i in range(B)])
        f0,r0=fixed(x,z,w,1)
        y4,r4=fixed(x,z,w,4)
        independent=ref(x,z,w)
        doc["reference"].append(dict(layer=layer,fixed1_vs_single=metric(f0,y0),
            fixed4_vs_single=metric(y4,y0),
            independent_rel_l2=float(torch.linalg.vector_norm(f0.float()-independent.float())/
                torch.linalg.vector_norm(independent.float()).clamp_min(1e-12))))
        doc["direct_controls"].append(dict(layer=layer,fixed4_vs_fixed1=metric(y4,f0),
            rstd_different_elements=int((r0.view(torch.int32)!=r4.view(torch.int32)).sum()),
            rstd_max_abs=float((r0-r4).abs().max())))
        # Run every target token at multiple row positions and tile counts.
        for count in (1,2,8,17,33,65,129,256):
            for mode in ("packed","contiguous"):
                ref_out=[];old=[];one=[];four=[]
                order=torch.arange(B,device=D) if mode=="packed" else torch.arange(B-1,-1,-1,device=D)
                for start in range(0,B,count):
                    ids=order[start:start+count]
                    # Pad by duplicating unrelated rows to hold the requested tile shape.
                    if ids.numel()<count:ids=torch.cat((ids,order[:count-ids.numel()]))
                    valid=min(count,B-start)
                    xx=x[ids];zz=z[ids]
                    if mode=="packed":zz=pack(zz)
                    old.append(orig(xx,zz,w)[:valid])
                    one.append(fixed(xx,zz,w,1)[0][:valid])
                    four.append(fixed(xx,zz,w,4)[0][:valid])
                    ref_out.append(y0[ids[:valid]])
                rr=torch.cat(ref_out)
                doc["rows"].append(dict(layer=layer,tokens=count,layout=mode,
                    dynamic_rows_per_block=guard.calc_rows_per_block(count*H,D),
                    original=metric(torch.cat(old),rr),fixed1=metric(torch.cat(one),rr),
                    fixed4=metric(torch.cat(four),rr)))
        save()
        print("NORM_LAYER",layer,"original_diff",sum(r["original"]["different_elements"] for r in doc["rows"] if r["layer"]==layer),
              "fixed1_diff",sum(r["fixed1"]["different_elements"] for r in doc["rows"] if r["layer"]==layer),flush=True)
    doc["pass_gate"]=(len(doc["rows"])==32 and all(r["fixed1"]["exact"] and r["fixed1"]["finite"] for r in doc["rows"])
        and all(r["fixed1_vs_single"]["exact"] and r["independent_rel_l2"]<.01 for r in doc["reference"]))
except Exception as exc:
 doc["error"]=type(exc).__name__+": "+str(exc)
 raise
finally:save()
print("NORM_GATE",len(doc["rows"]),doc["pass_gate"],"original_nonexact",sum(not r["original"]["exact"] for r in doc["rows"]),flush=True)
