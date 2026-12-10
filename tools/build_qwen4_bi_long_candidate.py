"""Compose V4 long-context candidate from the passing V3 overlay.

Long context is a separate explicit opt-in; the original V3 short route
and all non-BI selection behavior remain unchanged.
"""
import argparse
import difflib
import json
from pathlib import Path
import build_qwen4_bi_norm_candidate as prior

ROOT=prior.ROOT
BASE=prior.prior.BASE
COMMON=prior.prior.COMMON
NVIDIA=prior.prior.NVIDIA
OPS="vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
HELPER="vllm/v1/qwen4_bi_qsa_topk.py"
PINNED={
    COMMON:"288457f685af22c4b6a43d378bee8ba23c284a23096b50dc88cb4ff9f1ef5eb4",
    NVIDIA:"22adf97c7c3deb112c170ce5797e494ba809e68c0760c0c34a7f5cc0581efa3b",
    OPS:"797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6",
}
HELPER_SHA="416195a87cfedb644a31287c77e20473c174ffffb01038e4f1757166274b6415"
sha=prior.sha
once=prior.once

def common(s):
    s=once(s,"def require_indexer_config(config):\n    if not require_qwen4_bi_config(config, envs.VLLM_BATCH_INVARIANT):\n        return False",
        """def long_indexer_enabled(config):
    extra=getattr(config, "additional_config", None)
    return isinstance(extra, dict) and extra.get("qwen4_sm120_bi_long_context") is True


def require_indexer_config(config):
    if not require_qwen4_bi_config(config, envs.VLLM_BATCH_INVARIANT):
        if long_indexer_enabled(config):
            raise ValueError("Long-context Qwen4 BI requires the main experimental opt-in")
        return False""")
    s=once(s,"        not 1 <= model.max_model_len <= 1024",
        "        not 1 <= model.max_model_len <= (16384 if long_indexer_enabled(config) else 1024)")
    s=once(s,'raise ValueError("Experimental Qwen4 BI indexer requires tested short-context configuration")',
        'raise ValueError("Experimental Qwen4 BI indexer requires the tested bounded configuration")')
    s=once(s,"        super().__init__(kv_cache_spec, layer_names, vllm_config, device)\n        if self.is_circular_buffer:",
        """        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._long_context=long_indexer_enabled(vllm_config)
        if self.is_circular_buffer:""")
    s=once(s,"        if (md.max_seq_len > 1024 or md.num_actual_tokens > 1024\n                or md.decode_query_len > 1):",
        """        if (md.max_seq_len > (16384 if self._long_context else 1024)
                or md.num_actual_tokens > 1024 or md.decode_query_len > 1
                or (self._long_context and not 1 <= md.block_table.shape[1] <= (1 if self.is_circular_buffer else 18))):""")
    return s

def nvidia(s):
    s=once(s,"    require_indexer_config,","    require_indexer_config,\n    long_indexer_enabled,")
    s=once(s,"        self._qwen4_sm120_bi = require_indexer_config(vllm_config)",
        """        self._qwen4_sm120_bi = require_indexer_config(vllm_config)
        self._qwen4_sm120_bi_long = self._qwen4_sm120_bi and long_indexer_enabled(vllm_config)""")
    s=once(s,"            or raw_metadata.max_seq_len > 1024 or compressed_metadata.max_seq_len > 1024",
        """            or raw_metadata.max_seq_len > (16384 if self._qwen4_sm120_bi_long else 1024)
            or compressed_metadata.max_seq_len > (16384 if self._qwen4_sm120_bi_long else 1024)
            or (self._qwen4_sm120_bi_long and (
                raw_metadata.block_table.shape[1] != 1
                or not 1 <= compressed_metadata.block_table.shape[1] <= 18))""")
    anchor="                self.topk_backend,\n            )"
    if s.count(anchor)!=2:
        raise ValueError("Expected two selection dispatches")
    s=s.replace(anchor,"                self.topk_backend,\n                bi_canonical=self._qwen4_sm120_bi_long,\n            )")
    return s

def ops(s):
    s=once(s,"    prefill: bool,\n) -> None:\n    # gvr_2 where it can run",
        """    prefill: bool,
    *,
    bi_canonical: bool = False,
) -> None:
    if bi_canonical:
        if (not envs.VLLM_BATCH_INVARIANT or current_platform.get_device_capability() != (12, 0)
                or token_topk != 2048 or compress_ratio != 4 or topk_backend != "auto"
                or logits.shape[0] > 1024):
            raise ValueError("Unsupported experimental Qwen4 canonical selection")
        from vllm.v1.qwen4_bi_qsa_topk import canonical_qsa_topk

        canonical_qsa_topk(logits, visible_blocks, block_indices, 512)
        return
    # gvr_2 where it can run""")
    anchor='    topk_backend: str = "auto",\n) -> None:\n    """Score and select compressed'
    if s.count(anchor)!=2:
        raise ValueError("Expected two public selection signatures")
    s=s.replace(anchor,'    topk_backend: str = "auto",\n    *,\n    bi_canonical: bool = False,\n) -> None:\n    """Score and select compressed')
    guard='''    if bi_canonical and (
        q.dtype != torch.float8_e4m3fn or k_cache.dtype != q.dtype
        or q.shape[1:] != (4,128) or k_cache.shape[1:] != (272,1,128)
        or q.shape[0] > 1024 or not 1 <= page_table.shape[1] <= 18
        or token_topk != 2048 or compress_ratio != 4 or topk_backend != "auto"
    ):
        raise ValueError("Unsupported experimental Qwen4 canonical selection tensors")
'''
    # Only the two entry points, not unrelated assertions elsewhere.
    for fn in ("qsa_select_paged_decode","qsa_select_paged_prefill"):
        start=s.index("def "+fn+"(")
        at=s.index("    assert token_topk % compress_ratio == 0",start)
        s=s[:at]+guard+s[at:]
    s=once(s,"    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0",
        "    if bi_canonical and decode_query_len != 1:\n        raise ValueError(\"Canonical Qwen4 BI supports non-spec decode only\")\n    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0")
    s=once(s,"        prefill=False,\n    )","        prefill=False,\n        bi_canonical=bi_canonical,\n    )")
    s=once(s,"            prefill=True,\n        )","            prefill=True,\n            bi_canonical=bi_canonical,\n        )")
    return s

def build(output,patch_path=None):
    manifest=prior.build(output)
    diffs=[]
    for rel,fn in ((COMMON,common),(NVIDIA,nvidia),(OPS,ops)):
        p=output/rel
        raw=(p if p.exists() else BASE/rel).read_bytes()
        if sha(raw)!=PINNED[rel]:
            raise ValueError("Unexpected previous source "+rel)
        old=raw.decode("utf-8");new=fn(old);compile(new,rel,"exec")
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(new.encode("utf-8"))
        entry=manifest["files"].setdefault(rel,{"baseline":PINNED[rel]})
        entry["candidate"]=sha(p.read_bytes())
        diffs.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="a/"+rel,tofile="b/"+rel))
    raw=(ROOT/"prototypes"/HELPER).read_bytes()
    if sha(raw)!=HELPER_SHA:raise ValueError("Pinned canonical helper mismatch")
    compile(raw,HELPER,"exec")
    p=output/HELPER;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    manifest["files"][HELPER]={"baseline":None,"candidate":sha(raw)}
    diffs.extend(difflib.unified_diff([],raw.decode("utf-8").splitlines(keepends=True),fromfile="/dev/null",tofile="b/"+HELPER))
    manifest["scope"]="experimental Qwen4 SM120 V4; separate long-context opt-in up to 16384; step cap 1024; installed sources untouched"
    (output/"manifest.json").write_bytes((json.dumps(manifest,indent=2)+"\n").encode())
    if patch_path is not None:patch_path.write_bytes("".join(diffs).encode())
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("--patch",type=Path);a=p.parse_args()
    print(json.dumps(build(a.output,a.patch),indent=2))
