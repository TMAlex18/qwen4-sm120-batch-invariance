"""Opt-in gate-only overlay on the accepted strict Eager258 reference."""
import argparse,difflib,json
from pathlib import Path
import build_qwen4_threshold_candidate_v2 as eager
ROOT=eager.ROOT
POLICY=eager.POLICY
MODEL="vllm/models/qwen4_exp/nvidia/model.py"
LINEAR="vllm/model_executor/layers/linear.py"
FLAG="qwen4_sm120_bi_moe_gate"
POLICY_BASE="b0edfa3024080204460bc838bad717d9fe752309499500ce751205c7cbaecab3"
BASE_SHA={MODEL:"e8519db0ead8818c05136b90f19a5e16ffae884a4752250c3cc2880629ed1541",
          LINEAR:"086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0"}
EXTRA_DEPENDENCIES={
 "vllm/model_executor/models/qwen3_next.py":"102c7dbd87cb1216b5668db141a9197d46f1c14a2ee57c6570d755bb09d6bc36",
 "vllm/model_executor/layers/fused_moe/router/gate_linear.py":"12e8230cbd2be664037b2c1a49f414b9aeed11a63086862a6d28cf9ad6adc98c",
 "vllm/model_executor/layers/fused_moe/router/base_router.py":"ecc25fd904498d16e8658cd22f642f2d7600d0d5a7be8d07273664e69aef9043",
 "vllm/model_executor/layers/fused_moe/router/fused_moe_router.py":"440d2c292d592a93594857eac7efbb95a8dd85035fdcb6dbd8fd9a6563e8ea89",
 "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py":"152a2b28d21ec87e2594a3c2121b4ff2a3bc809b817121fc0018939bfc61bd75",
 "vllm/model_executor/layers/fused_moe/experts/triton_moe.py":"74f06c8ab8165483a644241f190da581010f746f928ca3f0b8c15ceeffe7575c",
}
sha=eager.sha
replace=eager.old.replace
def policy(s):
    s=replace(s,"def require_config(config, global_bi):",'''def moe_gate_enabled(config):
    extra = getattr(config, "additional_config", None)
    return isinstance(extra, dict) and extra.get("qwen4_sm120_bi_moe_gate") is True


def require_config(config, global_bi):''')
    s=replace(s,"if hc_down_enabled(config) or threshold_enabled(config):",
              "if hc_down_enabled(config) or threshold_enabled(config) or moe_gate_enabled(config):")
    s=replace(s,'    if threshold_enabled(config) and not hc_down_enabled(config):','''    if moe_gate_enabled(config) and not (
        threshold_enabled(config)
        and not getattr(parallel, "enable_expert_parallel", False)
        and not getattr(parallel, "enable_eplb", False)
        and not getattr(parallel, "use_ubatching", False)
        and getattr(text, "num_experts", None) == 256
        and getattr(text, "num_experts_per_tok", None) == 8
        and getattr(text, "moe_intermediate_size", None) == 512
        and getattr(text, "shared_expert_intermediate_size", None) == 512
        and getattr(text, "hidden_act", None) == "silu"
    ):
        raise ValueError("Unsupported experimental Qwen4 MoE gate configuration")
    if threshold_enabled(config) and not hc_down_enabled(config):''')
    return s
def model(s):
    s=replace(s,'        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n','''        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
        from vllm.v1.qwen4_bi import moe_gate_enabled, require_config

        if moe_gate_enabled(vllm_config):
            from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
            from vllm.model_executor.layers.linear import (
                ReplicatedLinear,
                UnquantizedLinearMethod,
            )
            from vllm.platforms import current_platform

            if not (
                require_config(vllm_config, envs.VLLM_BATCH_INVARIANT)
                and current_platform.get_device_capability() == (12, 0)
                and self.defer_shared_add
                and self.tp_size == self.ep_size == 1
                and not self.is_sequence_parallel and not self.enable_eplb
                and not self.is_fused_shared_expert_enabled
                and self.shared_expert is not None
                and self.shared_expert.expert_gate is self.shared_expert_gate
                and type(self.gate) is GateLinear
                and type(self.shared_expert_gate) is ReplicatedLinear
                and self.gate is not self.shared_expert_gate
                and self.gate.out_dtype in (None, torch.bfloat16)
            ):
                raise ValueError("Unsupported experimental Qwen4 MoE gate model")
            for gate, n in ((self.gate, 256), (self.shared_expert_gate, 1)):
                if not (
                    type(gate.quant_method) is UnquantizedLinearMethod
                    and gate.quant_config is None
                    and gate.bias is None and gate.tp_size == 1
                    and gate.weight.shape == (n, 2048)
                    and gate.weight.dtype == torch.bfloat16
                    and gate.weight.is_contiguous()
                    and not hasattr(gate, "_qwen4_sm120_bi_moe_gate_n")
                ):
                    raise ValueError("Unsupported experimental Qwen4 MoE gate layer")
                gate._qwen4_sm120_bi_moe_gate_n = n
''')
    return s
def linear(s):
    s=replace(s,"class UnquantizedLinearMethod(LinearMethodBase):",'''def _qwen4_bi_moe_gate_projection(x, layer, n, bias):
    """Fixed-K narrow gate for explicitly marked Qwen4 MoE instances only."""
    from vllm.model_executor.determinism import batch_invariant as bi

    w = layer.weight
    if (
        not envs.VLLM_BATCH_INVARIANT
        or n not in (1, 256)
        or type(layer.quant_method) is not UnquantizedLinearMethod
        or layer.quant_config is not None or bias is not None
        or layer.bias is not None or layer.tp_size != 1
        or getattr(layer, "_qwen4_sm120_bi_moe_gate_n", None) != n
        or x.ndim != 2 or x.shape[1] != 2048 or not 1 <= x.shape[0] <= 258
        or w.shape != (n, 2048) or x.dtype != torch.bfloat16
        or w.dtype != x.dtype or not x.is_cuda or w.device != x.device
        or not x.is_contiguous() or not w.is_contiguous()
    ):
        raise ValueError("Unsupported experimental Qwen4 MoE gate tensors")
    m, k = x.shape
    b = w.t()
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    sms = bi.num_compute_units(x.device.index)
    grid = (min(sms, bi.triton.cdiv(m, 16) * bi.triton.cdiv(n, 32)),)
    bi.matmul_kernel_persistent[grid](
        x, b, y, None, m, n, k,
        x.stride(0), x.stride(1), b.stride(0), b.stride(1),
        y.stride(0), y.stride(1), 1,
        NUM_SMS=sms, A_LARGE=False, B_LARGE=False, C_LARGE=False,
        HAS_BIAS=False, BLOCK_SIZE_M=16, BLOCK_SIZE_N=32,
        BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_warps=4, num_stages=3,
    )
    return y


class UnquantizedLinearMethod(LinearMethodBase):''')
    s=replace(s,'        if envs.VLLM_BATCH_INVARIANT and (\n            current_platform.is_cuda_alike() or current_platform.is_xpu()\n        ):','''        gate_n = getattr(layer, "_qwen4_sm120_bi_moe_gate_n", None)
        if gate_n is not None:
            return _qwen4_bi_moe_gate_projection(x, layer, gate_n, bias)
        if envs.VLLM_BATCH_INVARIANT and (
            current_platform.is_cuda_alike() or current_platform.is_xpu()
        ):''')
    return s
def build(output,patch_path=None):
    m=eager.build(output)
    assert len(m["files"])==15
    diff=[]
    for rel,h,fn in ((POLICY,POLICY_BASE,policy),(MODEL,BASE_SHA[MODEL],model),(LINEAR,BASE_SHA[LINEAR],linear)):
        p=output/rel
        if rel==POLICY:raw=p.read_bytes()
        else:
            assert m["dependencies"].pop(rel)==h
            raw=(eager.old.hc.v4.BASE/rel).read_bytes()
            assert not p.exists()
        assert sha(raw)==h,rel
        source=raw.decode("utf8");new=fn(source);compile(new,rel,"exec")
        assert not eager.unresolved(new)-eager.unresolved(source),rel
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(new.encode())
        m["files"].setdefault(rel,dict(baseline=h))["candidate"]=sha(p.read_bytes())
        diff.extend(difflib.unified_diff(source.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="a/"+rel,tofile="b/"+rel))
    m["dependencies"].update(EXTRA_DEPENDENCIES)
    m["scope"]="strict Eager258 plus two opt-in Qwen4 MoE gate projections; numerical/performance gates required"
    (output/"manifest.json").write_bytes((json.dumps(m,indent=2)+"\n").encode())
    if patch_path:patch_path.write_bytes("".join(diff).encode())
    return m
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);p.add_argument("--zip",type=Path);a=p.parse_args()
    assert not a.output.exists()
    m=build(a.output,a.patch)
    if a.zip:eager.old.hc.archive(a.output,a.zip);print("ARCHIVE_SHA",sha(a.zip.read_bytes()))
    print("MANIFEST",json.dumps(m))
