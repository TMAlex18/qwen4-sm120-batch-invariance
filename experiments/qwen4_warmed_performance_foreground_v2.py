"""One foreground, deadline-bounded performance arm per notebook cell.

The original v1 numerical worker and workload remain byte-pinned. Persist a
real supervisor journal and require the same physical device/boot across arms.
No allocation, auth handling, detached supervisor, retry, or synthetic result.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import zipfile

MODES=("off_eager","bi_eager","bi_graph")
PROBE_SHA="0794876fe12ee0e59d4487c6997f16cbfd5b1ccb132a2e907c1bb57e381174fd"
PLAN_SHA="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56"
ARCHIVES={4:"2b20a34ba05ab1a15f446b3c806dc4ee116d0f106891967421af1abfb7b142a2",
          5:"a0cd372d1062e3a64ef2ba9cc2e8cb922f8b985b7a91c60ef7cbac9604b1a47b"}
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def save(path,d):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="\n") as f:
        json.dump(d,f,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def load(path):return json.loads(path.read_bytes())
def run_name(run_id):
    require(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}",run_id) is not None,"invalid run ID")
    return "qwen4-warmed-performance-"+run_id
def new_journal(run_id,identity):
    return dict(schema=1,run_id=run_id,identity=identity,status="ready",mode_order=list(MODES),
                started_unix=time.time(),runs=[])
def check_next(work,status,mode,identity):
    require(status["schema"]==1 and status["identity"]==identity,"different device/boot")
    require(status["mode_order"]==list(MODES),"wrong mode order")
    require(status["status"]=="ready","suite not ready; inspect existing journal, never rerun in place")
    runs=status["runs"]
    require(len(runs)<len(MODES) and mode==MODES[len(runs)],"wrong next mode")
    for i,r in enumerate(runs):
        m=MODES[i]
        require(r["mode"]==m and r["status"]=="completed" and r["returncode"]==0 and r["completed_timed"]==70,"prior arm not complete")
        require(sha(work/(m+".json"))==r["report_sha256"] and sha(work/(m+".log"))==r["log_sha256"],"prior arm digest mismatch")
    require(not (work/(mode+".json")).exists() and not (work/(mode+".log")).exists(),"existing arm files")
def device_identity():
    fields=subprocess.check_output(["nvidia-smi","--query-gpu=name,compute_cap,uuid,memory.free","--format=csv,noheader,nounits"],text=True,timeout=15).strip().split(",")
    require(len(fields)==4 and "RTX PRO 6000" in fields[0] and fields[1].strip()=="12.0","wrong GPU")
    require(int(fields[3])>=90000,"GPU not free")
    return dict(gpu=fields[0].strip(),gpu_uuid=fields[2].strip(),boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
def stage_overlay(stage,version):
    folder=stage/f"qwen4-full-bi-overlay-v{version}"
    archive=folder.with_suffix(".zip")
    require(sha(archive)==ARCHIVES[version],"archive digest")
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        require(len(names)==14 and len(set(names))==14 and all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names),"invalid archive")
        if not folder.exists():
            folder.mkdir();z.extractall(folder)
        require(all((folder/n).is_file() and (folder/n).read_bytes()==z.read(n) for n in names),"staged overlay mismatch")
    return folder
def finish_row(status,row,report,log,rc):
    row.update(returncode=rc,finished_unix=time.time())
    if report.is_file():
        d=load(report)
        row.update(report_sha256=sha(report),report_status=d.get("status"),completed_timed=d.get("completed_timed",0))
    if log.is_file():row["log_sha256"]=sha(log)
    success=not row.get("timed_out",False) and rc==0 and row.get("report_status")=="completed" and row.get("completed_timed")==70 and "log_sha256" in row
    row["status"]="completed" if success else "failed"
    status["status"]=("completed" if len(status["runs"])==len(MODES) else "ready") if success else "partial_failure"
    if status["status"]!="ready":status["finished_unix"]=time.time()
    return success
def run(run_id,mode):
    import fcntl
    require(mode in MODES,"invalid mode")
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage")
    work=root/"baseline"/run_name(run_id);env=root/"vllm-env"
    cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
    probe=stage/"qwen4_warmed_performance_v1.py";plan=stage/"qwen4_warmed_performance_plan_v1.json"
    require(sha(probe)==PROBE_SHA and sha(plan)==PLAN_SHA,"worker/plan digest")
    require(len(list(Path("/content/Qwen4-35B-A3B").glob("*.safetensors")))==33,"model not restored")
    require((env/"bin/python").is_file(),"runtime not restored")
    # One lock across run IDs, held for the actual foreground computation.
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=device_identity()
        if not work.exists():
            require(mode==MODES[0],"new suite must start with pristine arm")
            work.mkdir()
            save(work/"supervisor.json",new_journal(run_id,identity))
        path=work/"supervisor.json";status=load(path)
        require(status["run_id"]==run_id,"run identity mismatch")
        check_next(work,status,mode,identity)
        overlay=stage_overlay(stage,5 if mode=="bi_graph" else 4)
        report=work/(mode+".json");log=work/(mode+".log")
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],
            CUDA_HOME=str(cuda),LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",
            LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_BREAKABLE_CUDAGRAPH="0",
            VLLM_BATCH_INVARIANT="0" if mode=="off_eager" else "1")
        row=dict(mode=mode,status="running",started_unix=time.time())
        status["runs"].append(row);status["status"]="running";save(path,status)
        active=None;rc=-1;start=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf-8") as out:
                active=subprocess.Popen([str(env/"bin/python"),str(probe),str(overlay),str(plan),str(report),mode],
                    env=E,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            row["worker_pid"]=active.pid;save(path,status)
            print("PERF_FOREGROUND_STARTED",run_id,mode,active.pid,flush=True)
            # This function does not return until the actual benchmark finishes.
            while active.poll() is None:
                if time.monotonic()-start>1800:
                    row["timed_out"]=True
                    raise TimeoutError("performance arm exceeded bounded deadline")
                with log.open(encoding="utf-8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                if chunk:
                    lines=[x for x in chunk.splitlines() if x.startswith("PERF_")]
                    if lines:print("\n".join(lines[-20:]),flush=True)
                time.sleep(5)
            rc=active.returncode
        finally:
            if active is not None and active.poll() is None:
                os.killpg(active.pid,signal.SIGTERM)
                try:active.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(active.pid,signal.SIGKILL);active.wait(timeout=10)
                rc=active.returncode
            row["elapsed_seconds"]=time.monotonic()-start
            success=finish_row(status,row,report,log,rc)
            save(path,status)
            print("PERF_FOREGROUND_FINISHED",mode,row["status"],row.get("report_sha256"),flush=True)
        require(success,"arm failed; preserve partial evidence and use a new run ID")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run_id");p.add_argument("mode",choices=MODES);a=p.parse_args()
    run(a.run_id,a.mode)
