"""Real-checkpoint, in-process Eager smoke for the experimental Qwen4 BI overlay.

The first gate is deliberately small and records actual scheduler/kernel routes.
It does not establish full-vocabulary equality, performance, or production support.
"""
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

overlay, cases_path, report_path = map(Path, sys.argv[1:4])
assert not report_path.exists()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest = json.loads((overlay / "manifest.json").read_bytes())
files = manifest["files"]
assert len(files) == 10
base = Path(sys.executable).parent.parent / "lib/python3.13/site-packages"
assert (base / "vllm/__init__.py").is_file()
for rel, h in files.items():
    assert sha(overlay / rel) == h["candidate"], rel
    if h["baseline"] is None:
        assert not (base / rel).exists(), rel
    else:
        assert sha(base / rel) == h["baseline"], rel

mapping = {rel[:-3].replace("/", "."): overlay / rel for rel in files}
assert not set(mapping) & set(sys.modules)

class OverlayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in mapping:
            return importlib.util.spec_from_file_location(fullname, mapping[fullname])

sys.meta_path.insert(0, OverlayFinder())
os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0",
                  VLLM_BATCH_INVARIANT="1", HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
root = Path("/content/Qwen4-35B-A3B")
assert len(list(root.glob("*.safetensors"))) == 33
assert (root / "tokenizer-compat").is_dir()
lock = json.loads(Path("/content/g4-restore-stage/g4-sm120-runtime/model-lock.json").read_bytes())
assert lock["repo"] == "Qwen/Qwen4-35B-A3B"
assert lock["revision"] == "849378c8db0d4537b7c6731738147378729d8920"
assert len(lock["files"]) == 54
assert all((root / x["path"]).is_file() and (root / x["path"]).stat().st_size == x["bytes"] for x in lock["files"])

report = dict(scope="targeted singleton vs mixed-step activation and state fingerprint trace",
              overlay=files, probe_sha256=sha(__file__), cases_sha256=sha(cases_path),
              checkpoint_revision=lock["revision"], status="initializing",
              diagnostic_runs=[])
def save():
    tmp=report_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(report_path)

save()
llm=None
try:
    import torch
    import collections
    from vllm import LLM, SamplingParams, envs
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.qwen4_exp.nvidia import model as model_module
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.nvidia import qsa_indexer as indexer
    from vllm.models.qwen4_exp.nvidia import ple_layer as ple
    from vllm.models.qwen4_exp.common.qsa_indexer import Qwen4ExperimentalBIIndexerBackend, require_indexer_config
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.v1 import qwen4_bi as policy
    from vllm.v1.core.sched import scheduler as sched
    from vllm.forward_context import get_forward_context

    assert torch.cuda.get_device_capability() == (12,0)
    report["device"]=torch.cuda.get_device_name()
    report["torch"]=str(torch.__version__)
    report["cuda"]=torch.version.cuda
    assert all(name in sys.modules and Path(sys.modules[name].__file__).resolve()==p.resolve()
               for name,p in mapping.items())
    assert envs.VLLM_BATCH_INVARIANT
    trace=collections.Counter()
    recording=False
    old_qsa=qsa_ops.qsa_sparse_paged_attention
    old_core=gdn.QwenGatedDeltaNetAttention._forward_core
    old_schedule=sched.Scheduler.schedule
    old_indexer=indexer.QSAIndexer.forward
    old_ple=ple.Qwen4ExpPLELayer._short_conv_dilated_dispatch
    def observed_indexer(self,*args,**kwargs):
        if recording and self._metadata() is not None:
            trace["indexer_calls"]+=1
            if (self._qwen4_sm120_bi and kwargs["attn"].use_fused_qsa_prepare
                    and not self.skip_topk and self.topk_backend=="auto"
                    and self.raw_key_cache.get_attn_backend() is Qwen4ExperimentalBIIndexerBackend
                    and self.compressed_key_cache.get_attn_backend() is Qwen4ExperimentalBIIndexerBackend):
                trace["indexer_candidate"]+=1
        return old_indexer(self,*args,**kwargs)
    def observed_ple(self,*args,**kwargs):
        if recording:
            trace["ple_calls"]+=1
            if (self._qwen4_sm120_bi and self.get_attn_backend() is ple.Qwen4ExperimentalBIPLEBackend):
                trace["ple_candidate"]+=1
        return old_ple(self,*args,**kwargs)
    def observed_qsa(*args,**kwargs):
        if recording:
            trace["qsa_calls"]+=1
            trace["qsa_fixed2" if kwargs.get("bi_fixed_split") else "qsa_not_fixed2"]+=1
        return old_qsa(*args,**kwargs)
    def observed_core(self,*args,**kwargs):
        if recording:
            m=get_forward_context().attn_metadata
            md=m.get(self.prefix) if isinstance(m,dict) else None
            if md is not None:
                trace["gdn_calls"]+=1
                if (self._qwen4_sm120_bi and self.gdn_prefill_backend=="triton"
                      and not self.enable_packed_recurrent_decode and not self.use_replayssm):
                    trace["gdn_candidate"]+=1
                else:trace["gdn_other"]+=1
                if md.num_prefills and md.num_decodes:trace["gdn_mixed"]+=1
                elif md.num_prefills:trace["gdn_prefill"]+=1
                elif md.num_decodes:trace["gdn_decode"]+=1
        return old_core(self,*args,**kwargs)
    def observed_schedule(self,*args,**kwargs):
        result=old_schedule(self,*args,**kwargs)
        if recording:
            trace["schedule_calls"]+=1
            if not self.qwen4_sm120_bi:trace["scheduler_other"]+=1
            for req_id,n in result.num_scheduled_tokens.items():
                req=self.requests.get(req_id)
                if req is None:continue
                # Counters are advanced before Scheduler.schedule returns.
                # Merely record scheduled step sizes, not an inferred phase.
                trace["scheduled_steps"]+=1
                if n>1:trace["multi_token_steps"]+=1
        return result
    qsa_ops.qsa_sparse_paged_attention=observed_qsa
    gdn.QwenGatedDeltaNetAttention._forward_core=observed_core
    sched.Scheduler.schedule=observed_schedule
    indexer.QSAIndexer.forward=observed_indexer
    ple.Qwen4ExpPLELayer._short_conv_dilated_dispatch=observed_ple

    params=dict(model=str(root),tokenizer=str(root/"tokenizer-compat"),tokenizer_mode="hf",
                trust_remote_code=False,dtype="bfloat16",tensor_parallel_size=1,
                language_model_only=True,gpu_memory_utilization=.94,max_model_len=1024,
                max_num_seqs=4,max_num_batched_tokens=256,enable_chunked_prefill=True,
                long_prefill_token_threshold=128,async_scheduling=False,
                enable_prefix_caching=False,kv_cache_dtype="bfloat16",
                mamba_cache_dtype="bfloat16",mamba_ssm_cache_dtype="float32",
                attention_config={"indexer_kv_dtype":"fp8"},
                enforce_eager=True,kernel_config={"enable_flashinfer_autotune":False},
                additional_config={"qwen4_sm120_bi":True,"gdn_prefill_backend":"triton"},
                generation_config="vllm",disable_log_stats=False)
    report["params"]=params
    print("BI_ENGINE_ARGS",flush=True)
    args=EngineArgs(**params)
    report["status"]="loading"
    save()
    print("BI_MODEL_LOADING",flush=True)
    started=time.monotonic()
    llm=LLM(**params)
    engine=llm.llm_engine
    assert type(engine.engine_core).__name__=="InprocClient"
    c=engine.vllm_config
    assert policy.require_config(c,envs.VLLM_BATCH_INVARIANT)
    assert require_indexer_config(c)
    assert str(c.compilation_config.cudagraph_mode).split(".")[-1]=="NONE"
    assert c.speculative_config is None and not c.cache_config.enable_prefix_caching
    report["actual_config"]=dict(
        architecture=c.model_config.architecture, text_config=type(c.model_config.hf_text_config).__name__,
        moe_backend=str(c.kernel_config.moe_backend),gdn_prefill_backend=c.additional_config["gdn_prefill_backend"],
        graph=str(c.compilation_config.cudagraph_mode),max_num_batched_tokens=c.scheduler_config.max_num_batched_tokens,
        async_scheduling=c.scheduler_config.async_scheduling, prefix_caching=c.cache_config.enable_prefix_caching,
        speculative_config=None, mamba_cache_dtype=c.cache_config.mamba_cache_dtype,
        mamba_ssm_cache_dtype=c.cache_config.mamba_ssm_cache_dtype)
    report["load_seconds"]=time.monotonic()-started
    report["status"]="running";save()
    print("BI_ENGINE_READY",json.dumps(report["actual_config"]),flush=True)

    # All hooks are installed after engine warmup. They copy only selected
    # request slices and never replace tensors or modify runtime sources.
    import dataclasses
    import inspect
    from collections import defaultdict
    fixture_path=Path(sys.argv[4])
    fixture=json.loads(fixture_path.read_bytes())
    report["fixture_sha256"]=sha(fixture_path)
    cases=json.loads(cases_path.read_bytes())
    primary={x["name"]:x["ids"] for x in cases if x["family"]=="primary"}
    prompts={"arithmetic":primary["arithmetic"],"science_en":primary["science_en"]}
    seed=prompts["arithmetic"];filler=[x for x in seed if 0<=x<248000]
    for n in (513,961):
        extra=n-len(seed)
        prompts[f"mixed_long_{n}"]=(filler*((extra+len(filler)-1)//len(filler)))[:extra]+seed
    assert fixture["prompt_sha256"]=={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()}
    report["diagnostic_runs"]=[]
    report["status"]="tracing";save()
    context=None
    current=None
    layer_ctx=None
    event_counts=defaultdict(int)
    handles=[]
    seen_layers=set()
    def digest(t):
        b=t.detach().contiguous()
        raw=b.view(torch.uint8).cpu().numpy().tobytes()
        return dict(shape=list(b.shape),dtype=str(b.dtype),sha256=hashlib.sha256(raw).hexdigest())
    def add(name,t,whole=False,axis=0):
        if context is None or not isinstance(t,torch.Tensor):return
        lo,hi,T=context["lo"],context["hi"],context["tokens"]
        if whole:
            u=t
        elif t.ndim>axis and t.shape[axis]==T:
            u=t.narrow(axis,lo,hi-lo)
        else:return
        ident=f"{layer_ctx}/{name}" if layer_ctx is not None else name
        n=event_counts[ident];event_counts[ident]+=1
        context["events"].append(dict(key=f"{ident}#{n}",**digest(u)))
    def tree(name,obj,depth=0):
        if depth>4:return
        if isinstance(obj,torch.Tensor):add(name,obj)
        elif isinstance(obj,(tuple,list)):
            for i,x in enumerate(obj):tree(f"{name}.{i}",x,depth+1)
        elif dataclasses.is_dataclass(obj) and not isinstance(obj,type):
            for f in dataclasses.fields(obj):tree(f"{name}.{f.name}",getattr(obj,f.name),depth+1)
        elif isinstance(obj,dict):
            for k,x in obj.items():
                if isinstance(k,str):tree(f"{name}.{k}",x,depth+1)
    model_cls=model_module.Qwen4ExpModel
    old_model=model_cls.forward
    model_signature=inspect.signature(old_model)
    def traced_model(self,*args,**kwargs):
        global context,layer_ctx
        if current is None or not current["instrumented"]:return old_model(self,*args,**kwargs)
        bound=model_signature.bind(self,*args,**kwargs).arguments
        pos=bound["positions"]
        pos=pos[0] if pos.ndim==2 else pos
        mdict=get_forward_context().attn_metadata
        md=next((v for v in mdict.values() if hasattr(v,"non_spec_state_indices_tensor") and hasattr(v,"non_spec_query_start_loc")),None)
        assert md is not None
        cu=md.non_spec_query_start_loc.cpu().tolist()
        ps=pos[:md.num_actual_tokens].cpu().tolist()
        target_len=len(prompts[current["target"]])
        candidates=[]
        for j,(lo,hi) in enumerate(zip(cu,cu[1:])):
            if hi-lo==target_len and ps[lo:hi]==list(range(target_len)):
                candidates.append((0,j,lo,hi))
            elif hi-lo==1 and target_len<=ps[lo]<target_len+current["capture_steps"]-1:
                candidates.append((ps[lo]-target_len+1,j,lo,hi))
        assert len(candidates)<=1, candidates
        if not candidates:return old_model(self,*args,**kwargs)
        step,req,lo,hi=candidates[0]
        assert step not in current["steps"],step
        context=dict(step=step,request_row=req,lo=lo,hi=hi,tokens=md.num_actual_tokens,
                     num_prefills=md.num_prefills,num_decodes=md.num_decodes,events=[])
        event_counts.clear();layer_ctx=None
        try:
            ids=bound.get("input_ids")
            if ids is not None:add("model.input_ids",ids)
            out=old_model(self,*args,**kwargs)
            tree("model.output",out)
            current["steps"][step]=context
            return out
        finally:context=None;layer_ctx=None
    model_cls.forward=traced_model

    layer_cls=model_module.Qwen4ExpDecoderLayer
    old_layer=layer_cls.forward
    layer_sig=inspect.signature(old_layer)
    def install_hooks(layer):
        # Child modules whose outputs retain the token axis. Hook all linear
        # projections within HC/GDN/MoE/PLE and the main child boundaries.
        for name,module in layer.named_modules():
            if not name:continue
            if (name in ("linear_attn","self_attn","mlp","ple","mlp.experts","mlp.shared_expert",
                        "mlp.gate","mlp.shared_expert_gate","linear_attn.norm","self_attn.indexer")
                    or name.endswith(("_proj","weight_down","weight_up","weight_down_block_inject"))
                    or name.startswith(("attn_hyper_connection.","mlp_hyper_connection."))):
                def hook(mod,args,out,name=name):
                    if context is not None:tree("module."+name,out)
                handles.append(module.register_forward_hook(hook))
    def traced_layer(self,*args,**kwargs):
        global layer_ctx
        if context is None:return old_layer(self,*args,**kwargs)
        previous=layer_ctx;layer_ctx=f"L{self.layer_idx:02d}"
        if id(self) not in seen_layers:
            install_hooks(self);seen_layers.add(id(self))
        bound=layer_sig.bind(self,*args,**kwargs).arguments
        try:
            for k in ("hidden_states","prev_block_output","prev_injection"):tree("input."+k,bound.get(k))
            # HC methods are called directly, so module hooks alone miss them.
            saved=[]
            for attr in ("attn_hyper_connection","mlp_hyper_connection"):
                obj=getattr(self,attr)
                for method in ("mix","combine","combine_and_mix"):
                    original=getattr(obj,method)
                    def wrapped(*a,_fn=original,_name=attr+"."+method,**kw):
                        y=_fn(*a,**kw);tree("hc."+_name,y);return y
                    # Store the original instance state exactly, then restore it.
                    saved.append((obj,method,method in obj.__dict__,obj.__dict__.get(method)))
                    setattr(obj,method,wrapped)
            try:out=old_layer(self,*args,**kwargs)
            finally:
                for obj,method,had,old in reversed(saved):
                    if had:setattr(obj,method,old)
                    else:delattr(obj,method)
            tree("output",out)
            return out
        finally:layer_ctx=previous
    layer_cls.forward=traced_layer

    old_traced_core=gdn.QwenGatedDeltaNetAttention._forward_core
    def traced_core(self,mixed_qkv,b,a,core_attn_out):
        if context is None:return old_traced_core(self,mixed_qkv,b,a,core_attn_out)
        md=get_forward_context().attn_metadata[self.prefix]
        slots=md.non_spec_state_indices_tensor
        j=context["request_row"]
        slot=int(slots[j].reshape(-1)[0].item())
        assert slot>0
        add("gdn.qkv",mixed_qkv);add("gdn.b",b);add("gdn.a",a)
        if context["step"]>0:
            add("gdn.conv_state_before",self.kv_cache[0][slot],whole=True)
            add("gdn.recurrent_state_before",self.kv_cache[1][slot],whole=True)
        old_traced_core(self,mixed_qkv,b,a,core_attn_out)
        add("gdn.core_out",core_attn_out)
        add("gdn.conv_state_after",self.kv_cache[0][slot],whole=True)
        add("gdn.recurrent_state_after",self.kv_cache[1][slot],whole=True)
    gdn.QwenGatedDeltaNetAttention._forward_core=traced_core

    old_update=gdn.causal_conv1d_update
    def traced_update(x,*args,**kwargs):
        y=old_update(x,*args,**kwargs)
        if context is not None and context["step"]>0:
            j=context["lo"]
            assert j<y.shape[0]
            add("gdn.conv_decode_out",y[j:j+1],whole=True)
        return y
    gdn.causal_conv1d_update=traced_update
    old_recurrent=gdn.fused_sigmoid_gating_delta_rule_update
    def traced_recurrent(*args,**kwargs):
        if context is not None and context["step"]>0:
            j=context["lo"]
            for k in ("q","k","v"):
                t=kwargs[k];assert t.ndim>=3 and j<t.shape[1]
                add("gdn.recurrent_"+k,t[:,j:j+1],whole=True)
        out=old_recurrent(*args,**kwargs)
        if context is not None and context["step"]>0:
            add("gdn.recurrent_out",out[0][:,j:j+1],whole=True)
        return out
    gdn.fused_sigmoid_gating_delta_rule_update=traced_recurrent

    def pack_output(o):
        c=o.outputs[0]
        return dict(ids=list(c.token_ids),top=[{str(int(k)):float(v.logprob) for k,v in step.items()} for step in c.logprobs],finish=c.finish_reason)
    def exact(a,b):
        return (a["ids"]==b["ids"] and a["finish"]==b["finish"] and len(a["top"])==len(b["top"])
                and all(x.keys()==y.keys() and all(struct.pack("!d",v)==struct.pack("!d",y[k]) for k,v in x.items()) for x,y in zip(a["top"],b["top"])))
    def run(label,names,target,instrumented,expected):
        global current,recording
        trace.clear()
        current=dict(label=label,names=names,target=target,instrumented=instrumented,capture_steps=5 if target=="arithmetic" else 7,steps={})
        t=time.monotonic()
        recording=True
        try:
            sp=SamplingParams(temperature=0,max_tokens=16,min_tokens=16,ignore_eos=True,logprobs=20,seed=0)
            got=llm.generate([{"prompt_token_ids":prompts[k]} for k in names],sp,use_tqdm=False)
            torch.cuda.synchronize()
            current["outputs"]=[pack_output(o) for o in got]
            current["prior_exact"]=[exact(x,y) for x,y in zip(current["outputs"],fixture["outputs"][expected])]
            current["trace"]=dict(trace);current["seconds"]=time.monotonic()-t
            if instrumented:
                assert set(current["steps"])==set(range(current["capture_steps"]))
                assert all(len(s["events"])>100 for s in current["steps"].values())
            else:assert not current["steps"]
            report["diagnostic_runs"].append(current);save()
            print("TRACE_RUN",label,"prior_exact",current["prior_exact"],"steps",len(current["steps"]),flush=True)
        finally:current=None;recording=False

    # The original 16-token counterexample and its reverse, plus an untraced
    # control, run in the same loaded process and configuration.
    for target,n in (("arithmetic",513),("science_en",961)):
        long=f"mixed_long_{n}";prefix=f"mixed_pair/{target}/{long}"
        run(target+"/control",[target,long],target,False,prefix)
        run(target+"/serial",[target],target,True,"mixed_ref/"+target)
        run(target+"/pair",[target,long],target,True,prefix)
        run(target+"/reverse",[long,target],target,True,f"mixed_pair/{long}/{target}")
    report["installed_source_unchanged"]=all((not (base/rel).exists()) if h["baseline"] is None else sha(base/rel)==h["baseline"] for rel,h in files.items())
    report["status"]="completed";save()
    print("TRACE_DONE",len(report["diagnostic_runs"]),flush=True)
except Exception as exc:
    report["status"]="error"
    report["error"]=type(exc).__name__+": "+str(exc)
    save()
    raise
finally:
    if llm is not None:
        try:llm.llm_engine.engine_core.shutdown()
        except Exception as exc:
            print("ENGINE_SHUTDOWN_ERROR",type(exc).__name__,flush=True)
