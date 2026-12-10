"""Run the actual patched GDN builder and core in a process-local overlay.

Uses synthetic projections and a minimal config fixture, not a complete engine.
"""
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

overlay, fixture_path, report_path = map(Path,sys.argv[1:4])
assert not report_path.exists()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=json.loads((overlay/"manifest.json").read_text())
base=Path(sys.executable).resolve().parent.parent/"lib/python3.13/site-packages"
# Resolve the runtime environment from its invocation path (bin/python may be a symlink).
base=Path(sys.executable).parent.parent/"lib/python3.13/site-packages"
assert (base/"vllm/__init__.py").is_file()
files=manifest["files"]
for rel, h in files.items():
    assert sha(overlay/rel)==h["candidate"],rel
    if h["baseline"] is None: assert not (base/rel).exists(),rel
    else: assert sha(base/rel)==h["baseline"],rel
assert len(files)==5
mapping={rel[:-3].replace("/","."):overlay/rel for rel in files}
assert not set(mapping)&set(sys.modules)
class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in mapping:
            return importlib.util.spec_from_file_location(fullname,mapping[fullname])
sys.meta_path.insert(0,Finder())

import torch
from vllm import envs
from vllm import config as config_module
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.v1.attention.backends import gdn_attn as meta
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention import selector
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.core.sched import scheduler
from vllm.v1 import qwen4_bi as policy

report={"scope":"real patched metadata builder and GDN core with synthetic tensors/config; not full engine",
        "device":torch.cuda.get_device_name(),"capability":list(torch.cuda.get_device_capability()),
        "overlay":files,"probe_sha256":sha(__file__),"fixture_sha256":sha(fixture_path),
        "rows":[],"guard_checks":{},"pass_gate":False}
def save():
    tmp=report_path.with_suffix(".tmp");tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(report_path)
def cfg(enable=True):
    text=type("Qwen4ExpTextConfig",(),{})()
    vars(text).update(linear_num_key_heads=16,linear_num_value_heads=32,linear_key_head_dim=128,
        linear_value_head_dim=128,linear_conv_kernel_dim=4)
    return NS(additional_config={"qwen4_sm120_bi":enable,"gdn_prefill_backend":"triton"},
        model_config=NS(hf_text_config=text,dtype=torch.bfloat16,enforce_eager=True,runner_type="generate",is_encoder_decoder=False),
        cache_config=NS(cache_dtype="auto",enable_prefix_caching=False,use_replayssm=False,use_kda_recoverssm=False),
        scheduler_config=NS(async_scheduling=False,max_num_batched_tokens=256,max_num_scheduled_tokens=None,
            long_prefill_token_threshold=0,max_num_seqs=8),
        parallel_config=NS(tensor_parallel_size=1,pipeline_parallel_size=1,data_parallel_size=1,
            prefill_context_parallel_size=1,decode_context_parallel_size=1),
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.NONE,max_cudagraph_capture_size=None),
        quant_config=None,speculative_config=None,kv_transfer_config=None,ec_transfer_config=None,lora_config=None,
        num_speculative_tokens=0)
try:
    assert torch.cuda.get_device_capability()==(12,0)
    assert all(Path(sys.modules[name].__file__).resolve()==p.resolve() for name,p in mapping.items())
    assert sha(fixture_path)=="69ac07b2d8edbcededb68e0f1d8c6baf109211ffa85850bd89e3ec15fb12455a"
    text=fixture_path.read_text(encoding="utf-8")
    marker="\nsave()\ntry:"
    assert text.count(marker)==1
    argv=sys.argv[:]
    sys.argv=[str(fixture_path),str(report_path.with_name("fixture_not_run.json"))]
    ns={"__name__":"gdn_reference_fixture","__file__":str(fixture_path)}
    try: exec(compile(text.split(marker,1)[0],str(fixture_path),"exec"),ns)
    finally:sys.argv=argv
    raw,aa,bb,w,A,bias,conv0,ssm0=(ns[k] for k in ("raw","aa","bb","w","A","bias","conv0","ssm0"))
    HK,HV,K,V,C,W,NPOOL=(ns[k] for k in ("HK","HV","K","V","C","W","NPOOL"))
    LENS,SLOTS,INITIAL=(ns[k] for k in ("LENS","SLOTS","INITIAL"))
    ix,starts,bits,metrics,run=(ns[k] for k in ("ix","starts","bits","metrics","run"))
    envs.VLLM_BATCH_INVARIANT=True
    c=cfg()
    assert policy.require_config(c,True)
    assert gdn._resolve_gdn_prefill_backend(c)==("triton","triton")
    assert not meta.GDNAttentionBackend.supports_batch_invariance()
    selector._cached_get_mamba_attn_backend.cache_clear()
    with patch.object(config_module,"get_current_vllm_config_or_none",return_value=c):
        assert selector.get_mamba_attn_backend(MambaAttentionBackendEnum.GDN_ATTN) is meta.Qwen4ExperimentalBIGDNAttentionBackend
    with patch.object(config_module,"get_current_vllm_config_or_none",return_value=cfg(False)):
        try:selector.get_mamba_attn_backend(MambaAttentionBackendEnum.GDN_ATTN)
        except RuntimeError:report["guard_checks"]["non_opt_in_rejected"]=True
        else:raise AssertionError("generic GDN admitted in global BI")
    spec=MambaSpec(block_size=1024,shapes=((C,W-1),(HV,V,K)),dtypes=(torch.bfloat16,torch.float32),
                   mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    builder=meta.Qwen4ExperimentalBIGDNAttentionBackend.get_builder_cls()(spec,["layer"],c,torch.device("cuda"))
    assert builder.qwen4_sm120_bi and builder.gdn_prefill_backend=="triton"
    assert scheduler.limit_prefill(0,65,64)==0 and scheduler.limit_prefill(0,129,128)==64
    report["guard_checks"]["scheduler_policy_linked"]=True
    def make_metadata(lens,prior,slots,prefilling):
        st=torch.tensor(starts(lens),dtype=torch.int32)
        seq=torch.tensor([p+n for p,n in zip(prior,lens)],dtype=torch.int32)
        common=CommonAttentionMetadata(query_start_loc=st.cuda(),query_start_loc_cpu=st,seq_lens=seq.cuda(),
            num_reqs=len(lens),num_actual_tokens=sum(lens),max_query_len=max(lens),max_seq_len=int(seq.max()),
            block_table_tensor=ix(slots).view(-1,1),slot_mapping=torch.arange(sum(lens),device="cuda",dtype=torch.int64),
            is_prefilling=torch.tensor(prefilling,dtype=torch.bool),seq_lens_cpu_upper_bound=seq)
        return builder.build(0,common)
    md=make_metadata([1],[0],[1],[True])
    assert md.num_prefills==1 and md.num_decodes==0
    report["guard_checks"]["new_single_token_prefill"]=True
    for label,lens,prior in (("resumed_single",[1],[64]),("misaligned_resume",[65],[63])):
        try:make_metadata(lens,prior,[1],[True])
        except RuntimeError:report["guard_checks"][label]=True
        else:raise AssertionError("invalid resume admitted: "+label)
    with torch.inference_mode():
        single={i:run([i],"split")[0][0] for i in range(4)}
        for group,order0 in (("decode",[0,1]),("prefill",[2,3]),("mixed",[0,1,2,3])):
            for condition in ("batch","repeat","reordered","relocated","strided_SD","companions_changed"):
                order=order0[:]
                if condition=="reordered":order=list(reversed(order)) if group!="mixed" else [1,0,3,2]
                slots=list(SLOTS[:len(order)]) if condition!="relocated" else [6,2,4,1][:len(order)]
                layout="SD" if condition=="strided_SD" else "DS"
                alter=condition=="companions_changed"
                cp=conv0.clone()
                cache_conv=cp if layout=="DS" else cp.transpose(1,2).contiguous()
                if layout=="SD":cp=cache_conv.transpose(1,2)
                sp=ssm0.clone()
                xx=[];a=[];b=[]
                for i,s in zip(order,slots):
                    cp[s].copy_(conv0[SLOTS[i]]);sp[s].copy_(ssm0[SLOTS[i]])
                    x,ap,bp=raw[i],aa[i],bb[i]
                    if alter and i!=order[0]:
                        x=-x;ap=-ap;bp=-bp;cp[s].neg_();sp[s].neg_()
                    xx.append(x);a.append(ap);b.append(bp)
                cp0=cp.clone();sp0=sp.clone()
                lens=[LENS[i] for i in order];cu=starts(lens)
                prior=[(64 if i==0 else 127 if i==1 else 64 if INITIAL[i] else 0) for i in order]
                md=make_metadata(lens,prior,slots,[i>=2 for i in order])
                ndec=sum(i<2 for i in order)
                assert md.num_decodes==md.num_decode_tokens==ndec and md.num_prefills==len(order)-ndec
                if md.num_prefills:
                    assert md.prefill_query_start_loc.cpu().tolist()==starts(lens[ndec:])
                    assert md.prefill_state_indices.cpu().tolist()==slots[ndec:]
                core=NS(prefix="layer",_qwen4_sm120_bi=True,use_replayssm=False,enable_packed_recurrent_decode=False,
                    gdn_prefill_backend="triton",kv_cache=(cache_conv,sp),conv1d=NS(weight=w[:,None,:],bias=None),
                    activation="silu",A_log=A,dt_bias=bias,num_k_heads=HK,num_v_heads=HV,head_k_dim=K,head_v_dim=V,
                    key_dim=HK*K,value_dim=HV*V,tp_size=1,beta_scale=1.)
                core.rearrange_mixed_qkv=MethodType(gdn.QwenGatedDeltaNetAttention.rearrange_mixed_qkv,core)
                core.chunk_gated_delta_rule=MethodType(gdn.ChunkGatedDeltaRule.forward_native,core)
                out=torch.full((sum(lens),HV,V),float("nan"),device="cuda",dtype=torch.bfloat16)
                with patch.object(gdn,"get_forward_context",return_value=NS(attn_metadata={"layer":md})),patch.object(gdn,"is_conv_state_dim_first",return_value=(layout=="DS")):
                    gdn.QwenGatedDeltaNetAttention._forward_core(core,torch.cat(xx).contiguous(),
                        torch.cat(b).contiguous(),torch.cat(a).contiguous(),out)
                torch.cuda.synchronize()
                unused=[j for j in range(NPOOL) if j not in slots]
                untouched=bits(cp[unused],cp0[unused]) and bits(sp[unused],sp0[unused])
                for j,(i,s) in enumerate(zip(order,slots)):
                    if alter and i!=order[0]:continue
                    checks={k:metrics(t,single[i][k]) for k,t in
                        (("output",out[cu[j]:cu[j+1]]),("recurrent_state",sp[s]),("conv_state",cp[s]))}
                    report["rows"].append(dict(group=group,condition=condition,request=i,slots_untouched=untouched,checks=checks))
                save()
                print("OVERLAY_CASE",group,condition,flush=True)
    report["installed_source_unchanged"]=all((not (base/rel).exists()) if h["baseline"] is None else sha(base/rel)==h["baseline"] for rel,h in files.items())
    report["pass_gate"]=(len(report["rows"])==43 and all(report["guard_checks"].values()) and
        len(report["guard_checks"])==5 and report["installed_source_unchanged"] and
        all(r["slots_untouched"] and all(d["exact"] and d["finite"] for d in r["checks"].values()) for r in report["rows"]))
except Exception as exc:
    report["error"]=type(exc).__name__+": "+str(exc)
    raise
finally:save()
print("OVERLAY_DONE",len(report["rows"]),report["pass_gate"],flush=True)
