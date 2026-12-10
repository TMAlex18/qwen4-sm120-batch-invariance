"""Extend the V2 Qwen4 BI overlay with the experimentally tested fixed-row GDN norm."""
import argparse
import difflib
import json
from pathlib import Path
import build_qwen4_bi_indexer_candidate as prior

ROOT = prior.ROOT
REL = prior.ple.core.gdn.GDN
HELPER = "vllm/v1/qwen4_bi_gdn_norm.py"
PREVIOUS = "cde5b072e28a166a5c0613d00fd3a827e6cd31c37d3dd8dc983e8dd3c5837b99"
NORM_SOURCE = "vllm/third_party/flash_linear_attention/ops/layernorm_guard.py"
NORM_SHA = "64ffce7f1f394b6fedabbca74d5dbca7b7b20c6af5d7a3988120764d5234d0de"
sha = prior.ple.core.sha
once = prior.once


def transform(s):
    s = once(s, "        core_attn_out = self.norm(core_attn_out, z)\n",
        """        if self._qwen4_sm120_bi:
            from vllm.v1.qwen4_bi_gdn_norm import fixed_gdn_rmsnorm

            core_attn_out = fixed_gdn_rmsnorm(
                core_attn_out, z, self.norm.weight, self.norm.eps,
                group_size=self.norm.group_size,
                norm_before_gate=self.norm.norm_before_gate,
                activation=self.norm.activation,
            )
        else:
            core_attn_out = self.norm(core_attn_out, z)
""")
    s = once(s, "        self._fused_gdn_gated_rms_norm = fused_gdn_gated_rms_norm\n",
        """        self._fused_gdn_gated_rms_norm = fused_gdn_gated_rms_norm
        if self._qwen4_sm120_bi and (
            fused_gdn_gated_rms_norm is not None
            or self.speculative_config is not None
            or self.gqa_interleaved_layout
            or self.norm.group_size is not None
            or not self.norm.norm_before_gate
            or self.norm.activation != "sigmoid"
            or self.norm.eps != 1e-6
        ):
            raise ValueError("Unsupported experimental Qwen4 BI gated norm route")
""")
    return s


def build(output, patch_path=None):
    manifest = prior.build(output)
    path = output / REL
    raw = path.read_bytes()
    if sha(raw) != PREVIOUS:
        raise ValueError("Unexpected previous GDN overlay source")
    old = raw.decode("utf-8")
    new = transform(old)
    compile(new, REL, "exec")
    path.write_bytes(new.encode("utf-8"))
    manifest["files"][REL]["candidate"] = sha(path.read_bytes())
    data = (ROOT / "prototypes" / HELPER).read_bytes()
    compile(data, HELPER, "exec")
    p = output / HELPER
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    manifest["files"][HELPER] = {"baseline": None, "candidate": sha(data)}
    manifest["scope"] = "experimental Qwen4 SM120 GDN/QSA/PLE/indexer overlay with fixed-row GDN norm; 1024-token limit; installed sources untouched"
    manifest["dependencies"] = {NORM_SOURCE: NORM_SHA}
    (output / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    if patch_path is not None:
        diff = list(difflib.unified_diff(old.splitlines(keepends=True),
            new.splitlines(keepends=True), fromfile="a/"+REL, tofile="b/"+REL))
        diff.extend(difflib.unified_diff([], data.decode("utf-8").splitlines(keepends=True),
            fromfile="/dev/null", tofile="b/"+HELPER))
        patch_path.write_bytes("".join(diff).encode("utf-8"))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--patch", type=Path)
    a = p.parse_args()
    print(json.dumps(build(a.output, a.patch), indent=2))
