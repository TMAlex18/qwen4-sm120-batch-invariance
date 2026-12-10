"""Extend the pinned GDN/QSA overlay with a scoped PLE capability.

This enables only the tested BF16 non-spec Eager PLE geometry, not generic
ShortConv or all PLE configurations. QSA indexer capability remains unchanged.
"""
import argparse
import difflib
import json
from pathlib import Path
import build_qwen4_bi_candidate as core

REL="vllm/models/qwen4_exp/nvidia/ple_layer.py"
BASE_SHA="b344ea19def91955d54e43df517b605f39d5029ffb7332c43e8676699ee49bbd"
OPS_REL="vllm/models/qwen4_exp/common/ops/ple.py"
OPS_SHA="02007290ab1a692d3a187501fb0943b7ce3676bc8ace463dedd98cd92e4cdd33"
once=core.once

def ple(s):
    s=once(s,"from vllm.compilation.breakable_cudagraph import eager_break_during_capture",
        "from vllm import envs\nfrom vllm.compilation.breakable_cudagraph import eager_break_during_capture")
    s=once(s,"from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum",
        "from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum\n"
        "from vllm.v1.qwen4_bi import require_config as require_qwen4_bi_config")
    s=once(s,"class Qwen4ExpPLELayer(nn.Module, MambaBase):",
        """class Qwen4ExperimentalBIPLEBackend(PleShortConvAttentionBackend):
    # Selected only by the validated Qwen4 experimental PLE layer.
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class Qwen4ExpPLELayer(nn.Module, MambaBase):""")
    s=once(s,"        self.use_sequence_parallel = use_sequence_parallel\n        model_config",
        "        self.use_sequence_parallel = use_sequence_parallel\n"
        "        self._qwen4_sm120_bi = require_qwen4_bi_config(vllm_config, envs.VLLM_BATCH_INVARIANT)\n"
        "        model_config")
    s=once(s,"        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation\n",
        """        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        if self._qwen4_sm120_bi and (
            self.use_sequence_parallel
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (12, 0)
            or self.hidden_size != 2048 or self.hc_count != 4
            or self.hc_hidden_size != 8192 or self.conv_kernel_size != 4
            or self.short_conv_dilation != 3 or self.conv_state_len != 9
            or int(config.ple_embed_dim) != 2048
            or self.get_state_dtype() != (torch.bfloat16,)
        ):
            raise ValueError("Unsupported experimental Qwen4 BI PLE geometry/backend")
""")
    s=once(s,"    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:\n        return PleShortConvAttentionBackend",
        "    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:\n"
        "        if self._qwen4_sm120_bi:\n"
        "            return Qwen4ExperimentalBIPLEBackend\n"
        "        return PleShortConvAttentionBackend")
    s=once(s,"        num_prefills = metadata.num_prefills\n        num_decodes = metadata.num_decodes",
        """        if getattr(self, "_qwen4_sm120_bi", False) and (
            metadata.spec_sequence_masks is not None
            or metadata.num_spec_decodes != 0
            or metadata.checkpoint is not None
            or inputs.dtype != torch.bfloat16
            or conv_state.dtype != torch.bfloat16
            or inputs.shape[-1] != 8192
            or conv_state.shape[1:] != (8192, 9)
            or conv_weights.shape != (8192, 4)
        ):
            raise RuntimeError("Unsupported experimental Qwen4 BI PLE execution")
        num_prefills = metadata.num_prefills
        num_decodes = metadata.num_decodes""")
    return s

def build(output,patch_path=None):
    # Do not edit the existing verified overlay builder or installed runtime.
    manifest=core.build(output)
    raw=(core.gdn.BASE/REL).read_bytes()
    if core.sha(raw)!=BASE_SHA or core.sha((core.gdn.BASE/OPS_REL).read_bytes())!=OPS_SHA:
        raise ValueError("Pinned PLE source mismatch")
    old=raw.decode("utf-8");new=ple(old);compile(new,REL,"exec")
    data=new.encode("utf-8")
    p=output/REL;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    manifest["files"][REL]={"baseline":BASE_SHA,"candidate":core.sha(data)}
    manifest["scope"]="experimental Qwen4 GDN/QSA/PLE overlay; installed sources untouched; indexer gate pending"
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    if patch_path is not None:
        patch_path.write_bytes("".join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="a/"+REL,tofile="b/"+REL)).encode("utf-8"))
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);a=p.parse_args()
    print(json.dumps(build(a.output,a.patch),indent=2))
