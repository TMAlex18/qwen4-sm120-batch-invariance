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

report = dict(scope="real checkpoint, constrained Eager BI smoke; Top-20 returned logprobs only",
              overlay=files, probe_sha256=sha(__file__), cases_sha256=sha(cases_path),
              checkpoint_revision=lock["revision"], status="initializing",
              rows=[], pass_gate=False)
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

    cases=json.loads(cases_path.read_bytes())
    primary={x["name"]:list(x["ids"]) for x in cases if x["family"]=="primary"}
    keys=["arithmetic","science_en","translation","geography"]
    prompts={k:primary[k] for k in keys}
    seed=prompts["arithmetic"]
    filler=[x for x in seed if 0<=x<248000]
    assert filler
    for n in (65,129,193,257):
        extra=n-len(seed)
        prompts[f"boundary_{n}"]=(filler*((extra+len(filler)-1)//len(filler)))[:extra]+seed
    assert all(len(prompts[f"boundary_{n}"])==n for n in (65,129,193,257))
    report["prompt_lengths"]={k:len(v) for k,v in prompts.items()}
    report["prompt_sha256"]={k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in prompts.items()}

    def metrics():
        z={}
        for m in llm.get_metrics():
            if m.name.startswith("vllm:iteration_tokens") and hasattr(m,"count"):
                z["iterations"]=z.get("iterations",0)+m.count
                z["iteration_tokens"]=z.get("iteration_tokens",0)+m.sum
            if m.name in ("vllm:prefix_cache_hits","vllm:spec_decode_num_draft_tokens","vllm:spec_decode_num_accepted_tokens") and hasattr(m,"value"):
                z[m.name]=z.get(m.name,0)+m.value
        return z

    def output(o,n):
        x=o.outputs[0]
        assert len(x.token_ids)==n and len(x.logprobs)==n
        top=[]
        for t in x.logprobs:
            assert len(t)>=20
            d={}
            for k,v in t.items():
                f=float(v.logprob)
                assert math.isfinite(f)
                d[str(int(k))]=struct.pack("!d",f).hex()
            top.append(d)
        return dict(ids=list(x.token_ids),top_bits=top,finish=x.finish_reason)

    refs={}
    def run(label,names,n,reference=False,short=False):
        global recording
        before=metrics();trace.clear();t=time.monotonic()
        sp=SamplingParams(temperature=0,max_tokens=n,min_tokens=n,ignore_eos=True,logprobs=20,seed=0)
        recording=True
        try:
            got=llm.generate([{"prompt_token_ids":prompts[k]} for k in names],sp,use_tqdm=False)
            torch.cuda.synchronize()
        finally:recording=False
        after=metrics();delta={k:after[k]-before.get(k,0) for k in after}
        assert len(got)==len(names)
        out=[output(x,n) for x in got]
        if reference:
            assert len(names)==1 and (names[0],n) not in refs
            refs[(names[0],n)]=out[0]
        checks=[dict(name=k,ids_exact=x["ids"]==refs[(k,n)]["ids"],
                     logprobs_exact=x["top_bits"]==refs[(k,n)]["top_bits"],
                     finish_exact=x["finish"]==refs[(k,n)]["finish"]) for k,x in zip(names,out)]
        route=dict(trace)
        route_ok=(route.get("qsa_calls",0)>0 and route.get("gdn_calls",0)>0
              and route.get("qsa_calls")==route.get("qsa_fixed2")
              and route.get("gdn_calls")==route.get("gdn_candidate")
              and route.get("indexer_calls",0)>0 and route.get("indexer_calls")==route.get("indexer_candidate")
              and route.get("ple_calls",0)>0 and route.get("ple_calls")==route.get("ple_candidate")
              and not route.get("scheduler_other",0) and route.get("schedule_calls",0)>0)
        no_cache_or_spec=all(delta.get(k,0)==0 for k in ("vllm:prefix_cache_hits","vllm:spec_decode_num_draft_tokens","vllm:spec_decode_num_accepted_tokens"))
        row=dict(label=label,names=names,limit=n,reference=reference,one_iteration_expected=short,
                 metrics=delta,trace=route,route_ok=route_ok,no_cache_or_spec=no_cache_or_spec,
                 one_iteration_ok=not short or delta.get("iterations")==1,seconds=time.monotonic()-t,
                 outputs=out,checks=checks)
        report["rows"].append(row);save()
        print("BI_SMOKE_CASE",label,"exact",sum(all(z[k] for k in ("ids_exact","logprobs_exact","finish_exact")) for z in checks),"/",len(checks),
              "iterations",delta.get("iterations"),"route",route_ok,flush=True)

    for k in keys:run("serial/"+k,[k],1,True,True)
    for k in keys:run("duplicate/"+k,[k]*4,1,short=True)
    run("mixed",keys,1,short=True)
    run("mixed_reverse",keys[::-1],1,short=True)
    run("mixed_repeat",keys,1,short=True)
    for k in ("arithmetic","science_en"):
        run("serial8/"+k,[k],8,True)
        run("duplicate8/"+k,[k]*4,8)
    run("mixed8",["arithmetic","science_en"],8)
    for n in (65,129,193,257):
        k=f"boundary_{n}";run("serial/"+k,[k],1,True)
        run("boundary_pair/"+k,[k,k],1)
    run("boundary_mixed",["boundary_257","boundary_129","arithmetic","geography"],1)
    report["installed_source_unchanged"]=all(
        (not (base/rel).exists()) if h["baseline"] is None else sha(base/rel)==h["baseline"]
        for rel,h in files.items())
    rs=report["rows"]
    report["summary"]=dict(calls=len(rs),comparisons=sum(len(r["checks"]) for r in rs if not r["reference"]),
        token_exact=sum(z["ids_exact"] for r in rs if not r["reference"] for z in r["checks"]),
        logprobs_exact=sum(z["logprobs_exact"] for r in rs if not r["reference"] for z in r["checks"]),
        route_exact=sum(r["route_ok"] for r in rs),mixed_gdn_calls=sum(r["trace"].get("gdn_mixed",0) for r in rs),
        indexer_calls=sum(r["trace"].get("indexer_calls",0) for r in rs),
        ple_calls=sum(r["trace"].get("ple_calls",0) for r in rs))
    report["pass_gate"]=(len(rs)==25 and report["installed_source_unchanged"] and
        all(r["route_ok"] and r["no_cache_or_spec"] and r["one_iteration_ok"] and
            all(z["ids_exact"] and z["logprobs_exact"] and z["finish_exact"] for z in r["checks"]) for r in rs))
    report["status"]="completed";save()
    print("BI_SMOKE_DONE",json.dumps(report["summary"]),report["pass_gate"],flush=True)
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
