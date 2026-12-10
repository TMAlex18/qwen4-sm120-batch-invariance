#!/usr/bin/env python3
"""Apply the QSA BI overlay after one exact baseline hash check."""
import argparse,hashlib,json,shutil
from pathlib import Path
import vllm
BASE_SHA='afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4'
PATCH_SHA='14dabc0b04a4a99c3b0fb57b0ecfa275e28246869fd7b626b7bb533f06229d6b'
ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"vendor-reference/vllm-0.35.0rc1.dev273+g020d3b0e4/vllm/models/qwen4_exp/nvidia/ops/qsa.py"
SOURCE=ROOT/"prototypes/vllm/models/qwen4_exp/nvidia/ops/qsa.py"
TARGET=Path(vllm.__file__).resolve().parent/"models/qwen4_exp/nvidia/ops/qsa.py"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument("--check",action="store_true");a=p.parse_args()
if sha(REFERENCE)!=BASE_SHA:raise SystemExit("Pinned reference hash mismatch; refusing to continue")
if sha(SOURCE)!=PATCH_SHA:raise SystemExit("Prototype hash mismatch; refusing to continue")
current=sha(TARGET)
if current==PATCH_SHA:print("QSA_BI_OVERLAY_ALREADY_APPLIED");raise SystemExit(0)
if current!=BASE_SHA:raise SystemExit(f"Unexpected target hash {current}; refusing to modify it")
if a.check:print("QSA_BI_OVERLAY_READY");raise SystemExit(0)
shutil.copyfile(SOURCE,TARGET)
if sha(TARGET)!=PATCH_SHA:raise SystemExit("Post-write hash mismatch")
(TARGET.parent/"qsa_bi_overlay.json").write_text(json.dumps({"baseline_sha256":BASE_SHA,"patched_sha256":PATCH_SHA,"reference":str(REFERENCE)},indent=2))
print("QSA_BI_OVERLAY_APPLIED",TARGET)
