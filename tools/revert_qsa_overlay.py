#!/usr/bin/env python3
"""Restore the exact pinned QSA source after verifying the overlay hash."""
import hashlib,shutil
from pathlib import Path
import vllm
BASE_SHA='afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4'
PATCH_SHA='14dabc0b04a4a99c3b0fb57b0ecfa275e28246869fd7b626b7bb533f06229d6b'
ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"vendor-reference/vllm-0.35.0rc1.dev273+g020d3b0e4/vllm/models/qwen4_exp/nvidia/ops/qsa.py"
TARGET=Path(vllm.__file__).resolve().parent/"models/qwen4_exp/nvidia/ops/qsa.py"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if sha(REFERENCE)!=BASE_SHA:raise SystemExit("Pinned reference hash mismatch; refusing to restore")
if sha(TARGET)!=PATCH_SHA:raise SystemExit("Target is not the expected QSA BI overlay; refusing to restore")
shutil.copyfile(REFERENCE,TARGET)
if sha(TARGET)!=BASE_SHA:raise SystemExit("Restored source hash mismatch")
meta=TARGET.parent/"qsa_bi_overlay.json"
if meta.exists():meta.unlink()
print("QSA_BI_OVERLAY_RESTORED",TARGET)
