"""Compose the verified GDN candidate with the opt-in fixed-2 QSA route.

The generated overlay never replaces installed vLLM source files.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path

import build_gdn_bi_candidate as gdn

ROOT = gdn.ROOT
OWNER = "vllm/models/qwen4_exp/nvidia/qsa.py"
OPS = "vllm/models/qwen4_exp/nvidia/ops/qsa.py"
PINNED = {
    OWNER: "870f85f546728d6d507f7ae74e02779c30d2c082ef4c383bcb7f58bd765dfc87",
    OPS: "afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4",
}
sha = gdn.sha
once = gdn.once


def owner(s):
    s = once(s, "from vllm.v1.worker.workspace import current_workspace_manager",
        "from vllm.v1.qwen4_bi import require_config as require_qwen4_bi_config\n"
        "from vllm.v1.worker.workspace import current_workspace_manager")
    s = once(s, "        self.use_flashinfer = not self.is_nvfp4 and is_flashinfer_qsa_supported(",
        "        self.qwen4_sm120_bi = require_qwen4_bi_config(vllm_config, envs.VLLM_BATCH_INVARIANT)\n"
        "        self.use_flashinfer = not self.qwen4_sm120_bi and not self.is_nvfp4 and is_flashinfer_qsa_supported(")
    s = once(s, "class Qwen4ExpQSAHiSparseBackend(Qwen4ExpQSABackend):",
        """class Qwen4ExperimentalBIQSABackend(Qwen4ExpQSABackend):
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class Qwen4ExpQSAHiSparseBackend(Qwen4ExpQSABackend):""")
    s = once(s, "        nn.Module.__init__(self)\n        cache_config = vllm_config.cache_config",
        "        nn.Module.__init__(self)\n"
        "        self._qwen4_sm120_bi = require_qwen4_bi_config(vllm_config, envs.VLLM_BATCH_INVARIANT)\n"
        "        cache_config = vllm_config.cache_config")
    s = once(s, """        self.attn_backend = (
            Qwen4ExpQSAHiSparseBackend if index_group else Qwen4ExpQSABackend
        )""",
        """        if self._qwen4_sm120_bi:
            if (index_group is not None or self.kv_cache_torch_dtype != torch.bfloat16
                    or self.num_heads != 16 or self.num_kv_heads != 2 or self.head_dim != 256
                    or config.indexer_compress_ratio != 4 or config.indexer_budget != 2048
                    or vllm_config.attention_config.resolve_indexer_kv_dtype("bf16") != "fp8"
                    or not current_platform.is_cuda() or torch.cuda.get_device_capability() != (12, 0)):
                raise ValueError("Unsupported experimental Qwen4 BI QSA geometry/backend")
            self.attn_backend = Qwen4ExperimentalBIQSABackend
        else:
            self.attn_backend = (
                Qwen4ExpQSAHiSparseBackend if index_group else Qwen4ExpQSABackend
            )""")
    s = once(s, """        self.flashinfer_qsa_supported = (
            index_group is None""",
        """        self.flashinfer_qsa_supported = (
            not self._qwen4_sm120_bi
            and index_group is None""")
    s = once(s, "            flashinfer_prefill = nvidia_metadata.flashinfer_prefill\n",
        """            flashinfer_prefill = nvidia_metadata.flashinfer_prefill
            if getattr(layer, "_qwen4_sm120_bi", False) and flashinfer_prefill is not None:
                raise RuntimeError("Unexpected FlashInfer prefill metadata in Qwen4 BI")
""")
    s = once(s, """            compress_ratio=layer.indexer.compress_ratio if valid_counts is None else 0,
            valid_counts=valid_counts,
        )""",
        """            compress_ratio=layer.indexer.compress_ratio if valid_counts is None else 0,
            valid_counts=valid_counts,
            bi_fixed_split=getattr(layer, "_qwen4_sm120_bi", False),
        )""")
    return s


def ops(s):
    s = once(s, "import torch\n", "import torch\n\nfrom vllm import envs\n")
    s = once(s, """    is_fp8: bool = False,
) -> tuple[int, int, int, int]:""",
        """    is_fp8: bool = False,
    *,
    bi_fixed_split: bool = False,
) -> tuple[int, int, int, int]:""")
    s = once(s, "    base_programs = num_rows * num_kv_heads\n",
        """    if bi_fixed_split:
        if not _is_sm120() or is_fp8 or num_kv_heads != 2 or num_columns <= 0:
            raise ValueError("Unsupported fixed-2 QSA configuration")
        tiles = triton.cdiv(num_columns, 64)
        return 64, 2, tiles, min(2, tiles)
    base_programs = num_rows * num_kv_heads
""")
    s = once(s, """    valid_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    \"\"\"Run sparse GQA""",
        """    valid_counts: torch.Tensor | None = None,
    bi_fixed_split: bool = False,
) -> torch.Tensor:
    \"\"\"Run sparse GQA""")
    s = once(s, "    if valid_counts is None and qsa_fp8.use_fp8_decode_kernel(\n",
        """    if bi_fixed_split and (
        not envs.VLLM_BATCH_INVARIANT or not _is_sm120()
        or q.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16 or valid_counts is not None
        or q.shape[1:] != (16, 256) or k_cache.shape[2] != 2
        or compress_ratio != 4 or indices.shape[1] != 512
    ):
        raise ValueError("Unsupported experimental Qwen4 BI QSA tensors")
    if valid_counts is None and qsa_fp8.use_fp8_decode_kernel(
""")
    s = once(s, """        valid_counts=valid_counts,
    )


def _qsa_sparse_paged_splitk(""",
        """        valid_counts=valid_counts,
        bi_fixed_split=bi_fixed_split,
    )


def _qsa_sparse_paged_splitk(""")
    s = once(s, """    valid_counts: torch.Tensor | None,
) -> torch.Tensor:
    \"\"\"The split-K kernel""",
        """    valid_counts: torch.Tensor | None,
    bi_fixed_split: bool = False,
) -> torch.Tensor:
    \"\"\"The split-K kernel""")
    s = once(s, """        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, is_fp8
    )""",
        """        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, is_fp8,
        bi_fixed_split=bi_fixed_split,
    )""")
    return s


def build(output, patch_path=None):
    manifest = gdn.build(output)
    diffs = []
    for rel, transform in ((OWNER, owner), (OPS, ops)):
        raw = (gdn.BASE / rel).read_bytes()
        if sha(raw) != PINNED[rel]:
            raise ValueError("Pinned source mismatch: " + rel)
        old = raw.decode("utf-8")
        new = transform(old)
        compile(new, rel, "exec")
        data = new.encode("utf-8")
        p = output / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        manifest["files"][rel] = {"baseline": sha(raw), "candidate": sha(data)}
        diffs.extend(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                     fromfile="a/" + rel, tofile="b/" + rel))
    manifest["scope"] = "experimental Qwen4 GDN/QSA source overlay; installed sources untouched"
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if patch_path is not None:
        patch_path.write_bytes("".join(diffs).encode("utf-8"))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--patch", type=Path)
    a = p.parse_args()
    print(json.dumps(build(a.output, a.patch), indent=2))
