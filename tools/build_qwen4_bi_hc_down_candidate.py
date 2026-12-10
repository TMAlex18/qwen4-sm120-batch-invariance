"""Reproducible, Eager-only HC down-projection candidate on frozen V4.

No global tuning-table mutation or new arithmetic. Use the already-tested
persistent GEMM with fixed M16/N64/K64 exclusively in the HC down path.
"""
import argparse,difflib,json,zipfile
from pathlib import Path
import build_qwen4_bi_long_candidate as v4
ROOT=v4.ROOT
POLICY="vllm/v1/qwen4_bi.py"
HC="vllm/models/qwen4_exp/nvidia/hyperconnection.py"
FLAG="qwen4_sm120_bi_hc_down"
BASE_POLICY="fbc4e4cfa7b5ae8889e32865c24a0e4b2695725e45a6777b5f60553220e49c02"
BASE_HC="32927826670ec210d6fd2c8ed055067cf47b705436ec13109ed238313a217ac9"
DEPENDENCIES={
    "vllm/third_party/flash_linear_attention/ops/layernorm_guard.py":"64ffce7f1f394b6fedabbca74d5dbca7b7b20c6af5d7a3988120764d5234d0de",
    "vllm/model_executor/determinism/batch_invariant.py":"94d52b1461bfb8982cc9fa7f1b7fb33b5b97cba4d033c52d534a138af79fa85c",
    "vllm/model_executor/determinism/batch_invariant_configs.py":"c76c3f24aaab067a72b869c73e5c767c08418e162508290a41ee79217abc4bb3",
    "vllm/model_executor/layers/linear.py":"086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0",
    "vllm/models/qwen4_exp/nvidia/ops/hc.py":"9452a8c52ebd90df6b9d5d5287c6c8a0d95e85748493fbf86cdec481aec8c7c4",
    "vllm/models/qwen4_exp/nvidia/model.py":"e8519db0ead8818c05136b90f19a5e16ffae884a4752250c3cc2880629ed1541",
}
sha=v4.sha
once=v4.once
def policy(s):
    s=once(s,"def require_config(config, global_bi):",'''def hc_down_enabled(config):
    extra = getattr(config, "additional_config", None)
    return isinstance(extra, dict) and extra.get("qwen4_sm120_bi_hc_down") is True


def require_config(config, global_bi):''')
    s=once(s,"    if not enabled(config):\n        return False",'''    if not enabled(config):
        if hc_down_enabled(config):
            raise ValueError("HC down tile requires the main Qwen4 BI opt-in")
        return False''')
    s=once(s,"    requested = config.additional_config.get(\"gdn_prefill_backend\", \"auto\")",'''    if hc_down_enabled(config):
        if not (
            config.additional_config.get("qwen4_sm120_bi_long_context") is True
            and not config.additional_config.get("qwen4_sm120_bi_decode_graph", False)
            and sched.max_num_batched_tokens == 258
            and sched.max_num_scheduled_tokens in (None, 258)
            and sched.max_num_seqs == 4
            and sched.long_prefill_token_threshold == 128
            and not sched.long_prefill_token_threshold_adaptive
            and 1 <= model.max_model_len <= 16384
            and getattr(text, "hidden_size", None) == 2048
            and getattr(text, "hc_count", None) == 4
            and getattr(text, "hc_lowrank", None) == 256
        ):
            raise ValueError("Unsupported experimental Qwen4 HC down configuration")
    requested = config.additional_config.get("gdn_prefill_backend", "auto")''')
    return s
def hyperconnection(s):
    s=once(s,"import vllm.envs as envs\n","import vllm.envs as envs\nfrom vllm.config import get_current_vllm_config_or_none\n")
    s=once(s,"    ReplicatedLinear,\n)","    ReplicatedLinear,\n    UnquantizedLinearMethod,\n)")
    s=once(s,"# ---------------------------------------------------------------------------\n# Gated-residual variant",'''def _qwen4_bi_hc_down_projection(x, layer, n):
    """Same BF16 GEMM, fixed K order, scoped to the audited HC down geometry."""
    from vllm.model_executor.determinism import batch_invariant as bi

    w = layer.weight
    expected = MergedColumnParallelLinear if n == 272 else ReplicatedLinear
    if (
        not envs.VLLM_BATCH_INVARIANT
        or n not in (256, 272)
        or type(layer) is not expected
        or type(layer.quant_method) is not UnquantizedLinearMethod
        or layer.quant_config is not None or layer.bias is not None
        or layer.return_bias or layer.skip_bias_add or layer.tp_size != 1
        or (n == 272 and (layer.gather_output or not layer.disable_tp
                          or layer.padding_size != 12))
        or x.ndim != 2 or x.shape[1] != 8192
        or not 1 <= x.shape[0] <= 258 or w.shape != (n, 8192)
        or x.dtype != torch.bfloat16 or w.dtype != x.dtype
        or not x.is_cuda or w.device != x.device
        or not x.is_contiguous() or not w.is_contiguous()
    ):
        raise ValueError("Unsupported experimental Qwen4 HC down tensors")
    m, k = x.shape
    b = w.t()
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    sms = bi.num_compute_units(x.device.index)
    grid = (min(sms, bi.triton.cdiv(m, 16) * bi.triton.cdiv(n, 64)),)
    bi.matmul_kernel_persistent[grid](
        x, b, y, None, m, n, k,
        x.stride(0), x.stride(1), b.stride(0), b.stride(1),
        y.stride(0), y.stride(1), 1,
        NUM_SMS=sms, A_LARGE=False, B_LARGE=False, C_LARGE=False,
        HAS_BIAS=False, BLOCK_SIZE_M=16, BLOCK_SIZE_N=64,
        BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_warps=4, num_stages=3,
    )
    return y


# ---------------------------------------------------------------------------
# Gated-residual variant''')
    s=once(s,"        self.use_combine = use_combine\n",'''        self.use_combine = use_combine
        from vllm.v1.qwen4_bi import hc_down_enabled, require_config

        vllm_config = get_current_vllm_config_or_none()
        self._qwen4_sm120_bi_hc_down = hc_down_enabled(vllm_config)
        if self._qwen4_sm120_bi_hc_down:
            if not (
                require_config(vllm_config, envs.VLLM_BATCH_INVARIANT)
                and current_platform.get_device_capability() == (12, 0)
                and (self.hidden_size, self.hc_count, self.hc_lowrank) == (2048, 4, 256)
                and config.params_dtype == torch.bfloat16
                and config.hc_per_branch_norm
            ):
                raise ValueError("Unsupported experimental Qwen4 HC down model")
''')
    s=once(s,'        """Down projection + SiLU; also returns injection logits if combined."""\n', '''        """Down projection + SiLU; also returns injection logits if combined."""
        if self._qwen4_sm120_bi_hc_down:
            if not self.use_combine:
                down = _qwen4_bi_hc_down_projection(
                    xn, self.input_mix_weight_down, 256
                )
                return hc_silu(down, self.hc_count), None
            down_and_injection = _qwen4_bi_hc_down_projection(
                xn, self.input_mix_weight_down_block_inject, 272
            )
            lowrank, injection, _ = down_and_injection.split(
                [self.hc_lowrank, self.hc_count, self.pad_size], dim=-1
            )
            return hc_silu(lowrank, self.hc_count), injection
''')
    return s
def build(output,patch_path=None):
    manifest=v4.build(output)
    assert len(manifest["files"])==13
    diffs=[]
    for rel,expected,fn in ((POLICY,BASE_POLICY,policy),(HC,BASE_HC,hyperconnection)):
        p=output/rel
        raw=(p if p.exists() else v4.BASE/rel).read_bytes()
        if sha(raw)!=expected:raise ValueError("source digest "+rel)
        old=raw.decode("utf8");new=fn(old);compile(new,rel,"exec")
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(new.encode())
        manifest["files"].setdefault(rel,{"baseline":expected})["candidate"]=sha(p.read_bytes())
        diffs.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="a/"+rel,tofile="b/"+rel))
    assert all(DEPENDENCIES[k]==v for k,v in manifest["dependencies"].items())
    manifest["dependencies"]=dict(DEPENDENCIES)
    manifest["scope"]="V4 Eager 258; opt-in HC down projection only; no Graph or global tuning-table change"
    (output/"manifest.json").write_bytes((json.dumps(manifest,indent=2)+"\n").encode())
    if patch_path is not None:patch_path.write_bytes("".join(diffs).encode())
    return manifest
def archive(output,zip_path):
    with zipfile.ZipFile(zip_path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(output.rglob("*")):
            if not p.is_file():continue
            info=zipfile.ZipInfo(p.relative_to(output).as_posix(),date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,p.read_bytes(),compresslevel=9)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);p.add_argument("--zip",type=Path)
    a=p.parse_args();assert not a.output.exists()
    m=build(a.output,a.patch)
    if a.zip:archive(a.output,a.zip);print("ARCHIVE_SHA",sha(a.zip.read_bytes()))
    print(json.dumps(m,indent=2))
