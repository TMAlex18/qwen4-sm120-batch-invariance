"""Run the pinned synthetic CUDA Graph probe on a restored G4 runtime."""
from pathlib import Path
import hashlib
import os
import subprocess

stage = Path("/content/g4-restore-stage")
base = Path("/content/qwen4-tools")
env = base / "vllm-env"
cuda = env / "lib/python3.13/site-packages/nvidia/cu13"
lib = cuda / "lib"
probe = stage / "qsa_fixed2_cuda_graph_probe.py"
fixture = stage / "qsa_multipage_reference_probe.py"
candidate = stage / "candidate_qsa.py"
report = base / "baseline/qsa_fixed2_cuda_graph_v1.json"
assert not report.exists()
for path, digest in (
    (probe, "b0d690d971a10861339e6b79e8e8870d7150fd72e5b394efb3ea93ac07cfe330"),
    (fixture, "43cb0a123c4524e3a150e1a7c2949b2ee40f38c2078ab40b00c374b7b4213694"),
    (candidate, "14dabc0b04a4a99c3b0fb57b0ecfa275e28246869fd7b626b7bb533f06229d6b"),
):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,memory.free",
                               "--format=csv,noheader,nounits"], text=True).strip().split(",")
assert len(gpu) == 3 and "RTX PRO 6000" in gpu[0] and gpu[1].strip() == "12.0"
assert int(gpu[2]) >= 3072
report.parent.mkdir(exist_ok=True)
E = dict(os.environ, PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],
         CUDA_HOME=str(cuda), LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",
         LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH", ""),
         PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
         TOKENIZERS_PARALLELISM="false")
print("GPU", gpu, flush=True)
print("GRAPH_PROBE_RUNNING", flush=True)
r = subprocess.run([str(env/"bin/python"), str(probe), str(fixture), str(candidate),
                    str(report)], env=E, timeout=300)
assert r.returncode == 0 and report.is_file()
with report.open("rb") as f:
    print("REPORT_SHA256", hashlib.file_digest(f, "sha256").hexdigest(), flush=True)
