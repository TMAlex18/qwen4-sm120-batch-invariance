"""Generate a hash-checked experimental GDN overlay and a reviewable patch.

No installed vLLM file is ever modified by this tool.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "vendor-reference/vllm-0.35.0rc1.dev273+g020d3b0e4"
HELPER = "vllm/v1/qwen4_bi.py"
GDN = "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
META = "vllm/v1/attention/backends/gdn_attn.py"
SELECTOR = "vllm/v1/attention/selector.py"
SCHED = "vllm/v1/core/sched/scheduler.py"
PINNED = {
    GDN: "7c174c46867216771c1d05eee0c49358f295bb662850e518a42ec5e4030032b1",
    META: "7d21df1536efe8cf88bde2757f6cb1d8e87c666cedd030db50532eb1c1bbe91e",
    SELECTOR: "b0a898629f620e52f6195aecd56787c22fb79f1dbf7062188edbbb3812030081",
    SCHED: "7b5133b17505030b2e06d97a2716beef4f3d75a9cc180f78657a78fbe9045078",
}
sha = lambda b: hashlib.sha256(b).hexdigest()


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError("ambiguous or absent anchor: " + old[:150])
    return s.replace(old, new, 1)


def gdn(s):
    s = once(s, "from vllm.v1.worker.workspace import current_workspace_manager",
        "from vllm.v1.qwen4_bi import enabled as qwen4_bi_enabled, require_config as require_qwen4_bi_config\n"
        "from vllm.v1.worker.workspace import current_workspace_manager")
    s = once(s, "    backend = str(backend_cfg).strip().lower()\n",
        "    backend = str(backend_cfg).strip().lower()\n"
        "    if require_qwen4_bi_config(vllm_config, envs.VLLM_BATCH_INVARIANT):\n"
        "        return backend, \"triton\"\n")
    s = once(s, "        super().__init__(config, vllm_config, prefix)\n\n        self.beta_scale",
        "        super().__init__(config, vllm_config, prefix)\n"
        "        self._qwen4_sm120_bi = require_qwen4_bi_config(vllm_config, envs.VLLM_BATCH_INVARIANT)\n"
        "        if self._qwen4_sm120_bi and (not current_platform.is_cuda()\n"
        "                or torch.cuda.get_device_capability() != (12, 0)):\n"
        "            raise ValueError(\"Experimental Qwen4 BI requires SM120\")\n\n"
        "        self.beta_scale")
    s = once(s, "        self.enable_packed_recurrent_decode = (\n            envs.VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE and self.beta_scale == 1.0\n        )",
        "        self.enable_packed_recurrent_decode = (\n"
        "            not self._qwen4_sm120_bi\n"
        "            and envs.VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE and self.beta_scale == 1.0\n        )")
    s = once(s, "        self.use_replayssm = self.cache_config.use_replayssm\n",
        "        self.use_replayssm = self.cache_config.use_replayssm\n"
        "        if self._qwen4_sm120_bi and self.get_state_dtype() != (torch.bfloat16, torch.float32):\n"
        "            raise ValueError(\"Experimental Qwen4 BI requires BF16 conv and FP32 recurrent state\")\n")
    s = once(s, "class QwenGatedDeltaNetAttention(GatedDeltaNetAttention):\n",
        "class QwenGatedDeltaNetAttention(GatedDeltaNetAttention):\n"
        "    def get_attn_backend(self):\n"
        "        if getattr(self, \"_qwen4_sm120_bi\", False):\n"
        "            from vllm.v1.attention.backends.gdn_attn import Qwen4ExperimentalBIGDNAttentionBackend\n"
        "            return Qwen4ExperimentalBIGDNAttentionBackend\n"
        "        return super().get_attn_backend()\n\n")
    s = once(s, "        assert isinstance(attn_metadata, GDNAttentionMetadata)\n\n        if (\n            (self.use_replayssm or self.enable_packed_recurrent_decode)",
        "        assert isinstance(attn_metadata, GDNAttentionMetadata)\n"
        "        if self._qwen4_sm120_bi and (attn_metadata.num_spec_decodes\n"
        "                or attn_metadata.spec_sequence_masks is not None\n"
        "                or attn_metadata.checkpoint is not None\n"
        "                or self.use_replayssm or self.enable_packed_recurrent_decode\n"
        "                or self.gdn_prefill_backend != \"triton\"):\n"
        "            raise RuntimeError(\"Unsupported GDN BI execution metadata or dispatch\")\n\n"
        "        if (\n            (self.use_replayssm or self.enable_packed_recurrent_decode)")
    s = once(s, "        prefill_post_conv = None\n        if (\n            attn_metadata.num_prefills > 0",
        """        prefill_post_conv = None
        if (self._qwen4_sm120_bi and attn_metadata.num_prefills > 0
                and attn_metadata.num_decodes > 0):
            # The builder has already rebased its conv launch metadata to the
            # prefill tail. Decode always uses the same update kernel.
            assert mixed_qkv_non_spec is not None
            assert non_spec_state_indices_tensor is not None
            ndec = attn_metadata.num_decode_tokens
            assert ndec == attn_metadata.num_decodes
            assert attn_metadata.prefill_query_start_loc is not None
            assert attn_metadata.prefill_state_indices is not None
            assert attn_metadata.prefill_has_initial_state is not None
            decode_conv = causal_conv1d_update(
                mixed_qkv_non_spec[:ndec].clone(), conv_state, conv_weights,
                self.conv1d.bias, self.activation,
                conv_state_indices=non_spec_state_indices_tensor[:ndec],
                validate_data=True,
            )
            prefill_conv = causal_conv1d_fn(
                mixed_qkv_non_spec[ndec:].transpose(0, 1), conv_weights,
                self.conv1d.bias, conv_states=conv_state,
                has_initial_state=attn_metadata.prefill_has_initial_state,
                cache_indices=attn_metadata.prefill_state_indices,
                query_start_loc=attn_metadata.prefill_query_start_loc,
                activation=self.activation, metadata=attn_metadata,
            ).transpose(0, 1)
            mixed_qkv_non_spec = torch.cat((decode_conv, prefill_conv), dim=0)
        elif (
            not self._qwen4_sm120_bi
            and attn_metadata.num_prefills > 0""")
    return s


def metadata(s):
    s = once(s, "from vllm._aiter_ops import rocm_aiter_ops",
             "from vllm import envs\nfrom vllm._aiter_ops import rocm_aiter_ops")
    s = once(s, "from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec",
        "from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec\n"
        "from vllm.v1.qwen4_bi import require_config as require_qwen4_bi_config")
    s = once(s, "\n\n@dataclass\nclass GDNAttentionMetadata:",
        """

class Qwen4ExperimentalBIGDNAttentionBackend(GDNAttentionBackend):
    # Only selected through the explicitly validated Qwen4 experiment.
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


@dataclass
class GDNAttentionMetadata:""")
    s = once(s, "        self.num_speculative_blocks = get_mamba_num_speculative_blocks(vllm_config)\n",
        "        self.qwen4_sm120_bi = require_qwen4_bi_config(vllm_config, envs.VLLM_BATCH_INVARIANT)\n"
        "        self.num_speculative_blocks = get_mamba_num_speculative_blocks(vllm_config)\n")
    s = once(s, "            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (\n",
        """            if self.qwen4_sm120_bi and m.is_prefilling is not None:
                resumed_prefill = m.is_prefilling & (query_lens_cpu > 0) & ~no_prior_state
                prior = m.seq_lens_cpu_upper_bound - query_lens_cpu
                if bool((resumed_prefill & ((query_lens_cpu == 1) | (prior % 64 != 0))).any()):
                    raise RuntimeError("Unexpected unaligned or single-token resumed BI prefill")
            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
""")
    s = once(s, "                compute_causal_conv1d_metadata(\n                    non_spec_query_start_loc_cpu,\n                    device=query_start_loc.device,\n                )",
        """                compute_causal_conv1d_metadata(
                    prefill_query_start_loc_cpu if self.qwen4_sm120_bi else non_spec_query_start_loc_cpu,
                    device=query_start_loc.device,
                )""")
    return s


def selector(s):
    s = once(s, '    """Select which mamba attention backend to use and lazily import it."""\n    return _cached_get_mamba_attn_backend(mamba_type)',
        '''    """Select which mamba attention backend to use and lazily import it."""
    # Config-dependent experimental selection must not enter the global cache.
    if mamba_type == MambaAttentionBackendEnum.GDN_ATTN:
        from vllm.config import get_current_vllm_config_or_none
        from vllm.v1.qwen4_bi import require_config
        config = get_current_vllm_config_or_none()
        if config is not None and require_config(config, envs.VLLM_BATCH_INVARIANT):
            from vllm.v1.attention.backends.gdn_attn import Qwen4ExperimentalBIGDNAttentionBackend
            return Qwen4ExperimentalBIGDNAttentionBackend
    return _cached_get_mamba_attn_backend(mamba_type)''')
    return s


def scheduler(s):
    s = once(s, "from vllm.compilation.cuda_graph import CUDAGraphStat",
        "from vllm import envs\nfrom vllm.compilation.cuda_graph import CUDAGraphStat")
    s = once(s, "from vllm.v1.request import Request, RequestStatus, StreamingUpdate",
        "from vllm.v1.request import Request, RequestStatus, StreamingUpdate\n"
        "from vllm.v1.qwen4_bi import limit_prefill, require_config as require_qwen4_bi_config")
    s = once(s, "        self.vllm_config = vllm_config\n        self.scheduler_config",
        "        self.vllm_config = vllm_config\n"
        "        self.qwen4_sm120_bi = require_qwen4_bi_config(vllm_config, envs.VLLM_BATCH_INVARIANT)\n"
        "        self.scheduler_config")
    s = once(s, "            num_new_tokens = self._reserve_prefill_lookahead(\n                request, request.num_computed_tokens, num_new_tokens\n            )",
        """            num_new_tokens = self._reserve_prefill_lookahead(
                request, request.num_computed_tokens, num_new_tokens
            )
            if self.qwen4_sm120_bi:
                num_new_tokens = limit_prefill(
                    request.num_computed_tokens, request.num_prompt_tokens, num_new_tokens
                )""")
    s = once(s, "                    num_new_tokens = self._reserve_prefill_lookahead(\n                        request, num_computed_tokens, num_new_tokens\n                    )",
        """                    num_new_tokens = self._reserve_prefill_lookahead(
                        request, num_computed_tokens, num_new_tokens
                    )
                    if self.qwen4_sm120_bi:
                        num_new_tokens = limit_prefill(
                            num_computed_tokens, request.num_prompt_tokens, num_new_tokens
                        )""")
    s = once(s, "        assert request.status == RequestStatus.RUNNING, (\n            \"Only running requests can be preempted\"\n        )",
        """        if self.qwen4_sm120_bi:
            raise RuntimeError("Preemption is outside the experimental Qwen4 BI contract")
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )""")
    s = once(s, "    def add_request(self, request: Request) -> None:\n        self._idle_step = None",
        """    def add_request(self, request: Request) -> None:
        if self.qwen4_sm120_bi and (request.has_encoder_inputs or request.resumable):
            raise ValueError("Experimental Qwen4 BI supports only non-streaming text input")
        self._idle_step = None""")
    return s


def build(output, patch_path=None):
    transforms = {GDN:gdn, META:metadata, SELECTOR:selector, SCHED:scheduler}
    items = {}
    diffs = []
    for rel, fn in transforms.items():
        original = (BASE / rel).read_bytes()
        if sha(original) != PINNED[rel]:
            raise ValueError("Pinned source mismatch: " + rel)
        old = original.decode("utf-8")
        new = fn(old)
        compile(new, rel, "exec")
        data = new.encode("utf-8")
        items[rel] = (original, data)
        diffs.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),
                                        fromfile="a/"+rel,tofile="b/"+rel))
    data = (ROOT / "prototypes" / HELPER).read_bytes()
    compile(data, HELPER, "exec")
    items[HELPER] = (None, data)
    diffs.extend(difflib.unified_diff([],data.decode("utf-8").splitlines(keepends=True),
                                    fromfile="/dev/null",tofile="b/"+HELPER))
    output.mkdir(parents=True,exist_ok=False)
    manifest = {"scope":"experimental source overlay; installed sources untouched","files":{}}
    for rel,(old,new) in items.items():
        p=output/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(new)
        manifest["files"][rel]={"baseline":sha(old) if old is not None else None,"candidate":sha(new)}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    if patch_path is not None:
        patch_path.write_bytes("".join(diffs).encode("utf-8"))
    return manifest


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--patch",type=Path)
    a=p.parse_args()
    print(json.dumps(build(a.output,a.patch),indent=2))
