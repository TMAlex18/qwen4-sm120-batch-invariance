"""Compose the validated GDN/QSA/PLE overlay with scoped short-context indexer support."""
import argparse
import difflib
import json
from pathlib import Path
import build_qwen4_bi_ple_candidate as ple

ROOT=ple.core.ROOT
BASE=ple.core.gdn.BASE
COMMON="vllm/models/qwen4_exp/common/qsa_indexer.py"
NVIDIA="vllm/models/qwen4_exp/nvidia/qsa_indexer.py"
PINNED={
    COMMON:"24bbe175c54f74f71f11017d7cc945c000c5631888f8d1b07f9ff6cc34dabf66",
    NVIDIA:"36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202",
}
once=ple.once

def common(s):
    s=once(s,"from vllm.config import (","from vllm import envs\nfrom vllm.config import (")
    s=once(s,"\n\ndef canonical_qsa_rope_positions(",
        """

from vllm.v1.qwen4_bi import require_config as require_qwen4_bi_config


def require_indexer_config(config):
    if not require_qwen4_bi_config(config, envs.VLLM_BATCH_INVARIANT):
        return False
    model=config.model_config
    sched=config.scheduler_config
    text=model.hf_text_config
    if (
        not 1 <= model.max_model_len <= 1024
        or not 1 <= sched.max_num_batched_tokens <= 1024
        or not 1 <= sched.max_num_seqs <= 4
        or not model.uses_mrope
        or text.indexer_n_heads != 4 or text.indexer_kv_heads != 1
        or text.indexer_head_dim != 128 or text.indexer_compress_ratio != 4
        or text.indexer_budget != 2048
        or config.attention_config.resolve_indexer_kv_dtype("bf16") != "fp8"
        or config.kernel_config.sparse_indexer_topk_backend != "auto"
        or getattr(config.attention_config,"hisparse_config",None) is not None
    ):
        raise ValueError("Experimental Qwen4 BI indexer requires tested short-context configuration")
    return True


def canonical_qsa_rope_positions(""")
    s=once(s,"class _QSAIndexerCache(nn.Module, AttentionLayerBase):",
        """class Qwen4ExperimentalBIIndexerMetadataBuilder(QSAIndexerMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        if not require_indexer_config(vllm_config):
            raise ValueError("Experimental Qwen4 BI indexer requires explicit opt-in")
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
            raise ValueError("Experimental Qwen4 BI indexer requires SM120")
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if self.is_circular_buffer:
            valid = self.storage_block_size == 4 and kv_cache_spec.dtype == torch.bfloat16 and kv_cache_spec.head_size == 140
        else:
            valid = (self.storage_block_size == 272 and self.compress_ratio == 4
                     and kv_cache_spec.dtype == torch.float8_e4m3fn and kv_cache_spec.head_size == 128)
        if not valid:
            raise ValueError("Unsupported Qwen4 BI indexer cache spec")

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        md=super().build(common_prefix_len,common_attn_metadata,fast_build)
        if (md.max_seq_len > 1024 or md.num_actual_tokens > 1024
                or md.decode_query_len > 1):
            raise RuntimeError("Unsupported Qwen4 BI indexer metadata")
        return md


class Qwen4ExperimentalBIIndexerBackend(QSAIndexerBackend):
    @staticmethod
    def get_builder_cls():
        return Qwen4ExperimentalBIIndexerMetadataBuilder

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class _QSAIndexerCache(nn.Module, AttentionLayerBase):""")
    s=once(s,"        super().__init__()\n        if head_size <= 0:",
        """        super().__init__()
        self._qwen4_sm120_bi = require_indexer_config(vllm_config)
        if self._qwen4_sm120_bi and (
            compress_ratio != 4
            or (head_size, dtype) not in ((140, torch.bfloat16), (128, torch.float8_e4m3fn))
        ):
            raise ValueError("Unsupported Qwen4 BI indexer key cache")
        if head_size <= 0:""")
    s=once(s,"    def get_attn_backend(self) -> type[AttentionBackend]:\n        return QSAIndexerBackend",
        """    def get_attn_backend(self) -> type[AttentionBackend]:
        if self._qwen4_sm120_bi:
            return Qwen4ExperimentalBIIndexerBackend
        return QSAIndexerBackend""")
    return s

def nvidia(s):
    s=once(s,"    canonical_qsa_rope_positions,","    canonical_qsa_rope_positions,\n    require_indexer_config,")
    s=once(s,"        super().__init__()\n        if vllm_config.cache_config is None:",
        "        super().__init__()\n        self._qwen4_sm120_bi = require_indexer_config(vllm_config)\n        if vllm_config.cache_config is None:")
    s=once(s,"        self.prefix = prefix\n        # MTP step 0",
        """        if self._qwen4_sm120_bi and (
            not self.use_fused_pre_indexer
            or tuple(getattr(rotary_emb,"mrope_section",()) or ()) != (11,11,10)
        ):
            raise ValueError("Unsupported Qwen4 BI indexer rotary or fused prepare")
        self.prefix = prefix
        # MTP step 0""")
    s=once(s,"        raw_metadata, compressed_metadata = metadata\n        num_tokens",
        """        raw_metadata, compressed_metadata = metadata
        if self._qwen4_sm120_bi and (
            not attn.use_fused_qsa_prepare or self.skip_topk
            or self.topk_backend != "auto"
            or raw_metadata.max_seq_len > 1024 or compressed_metadata.max_seq_len > 1024
            or raw_metadata.num_actual_tokens > 1024
            or raw_metadata.storage_block_size != 4
            or compressed_metadata.storage_block_size != 272
            or compressed_metadata.compress_ratio != 4
        ):
            raise RuntimeError("Unsupported Qwen4 BI indexer dispatch")
        num_tokens""")
    return s

def build(output,patch_path=None):
    manifest=ple.build(output)
    diffs=[]
    for rel,fn in ((COMMON,common),(NVIDIA,nvidia)):
        raw=(BASE/rel).read_bytes()
        if ple.core.sha(raw)!=PINNED[rel]:
            raise ValueError("Pinned source mismatch: "+rel)
        old=raw.decode("utf-8");new=fn(old);compile(new,rel,"exec")
        data=new.encode("utf-8")
        p=output/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        manifest["files"][rel]={"baseline":PINNED[rel],"candidate":ple.core.sha(data)}
        diffs.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="a/"+rel,tofile="b/"+rel))
    manifest["scope"]="experimental Qwen4 SM120 GDN/QSA/PLE/indexer overlay; 1024-token limit; installed sources untouched"
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    if patch_path is not None:
        patch_path.write_bytes("".join(diffs).encode("utf-8"))
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);a=p.parse_args()
    print(json.dumps(build(a.output,a.patch),indent=2))
