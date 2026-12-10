"""Bounded detached supervisor for the three-mode warmed benchmark."""
import hashlib,json,os,signal,subprocess,sys,time,traceback,zipfile
from pathlib import Path

root=Path("/content/qwen4-tools")
stage=Path("/content/g4-restore-stage")
env=root/"vllm-env"
cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
work=root/"baseline/qwen4-warmed-performance-v1"
probe=stage/"qwen4_warmed_performance_v1.py"
plan=stage/"qwen4_warmed_performance_plan_v1.json"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert work.is_dir()
assert sha(probe)=="0794876fe12ee0e59d4487c6997f16cbfd5b1ccb132a2e907c1bb57e381174fd"
assert sha(plan)=="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56"
overlays={}
for version,digest in ((4,"2b20a34ba05ab1a15f446b3c806dc4ee116d0f106891967421af1abfb7b142a2"),(5,"a0cd372d1062e3a64ef2ba9cc2e8cb922f8b985b7a91c60ef7cbac9604b1a47b")):
    folder=stage/f"qwen4-full-bi-overlay-v{version}";archive=folder.with_suffix(".zip")
    assert sha(archive)==digest and folder.is_dir()
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==14
        for n in z.namelist():assert (folder/n).read_bytes()==z.read(n),n
    overlays[version]=folder
assert len(list(Path("/content/Qwen4-35B-A3B").glob("*.safetensors")))==33
E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],
    CUDA_HOME=str(cuda),LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",
    LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
    PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_BREAKABLE_CUDAGRAPH="0")
modes=["off_eager","bi_eager","bi_graph"]
status_path=work/"supervisor.json"
assert not status_path.exists()
status=dict(schema=1,pid=os.getpid(),status="running",mode_order=modes,started_unix=time.time(),runs=[])
def save():
    p=status_path.with_suffix(".tmp");p.write_text(json.dumps(status,indent=2,allow_nan=False));p.replace(status_path)
def gpu_free():
    fields=subprocess.check_output(["nvidia-smi","--query-gpu=name,compute_cap,memory.free","--format=csv,noheader,nounits"],text=True,timeout=15).strip().split(",")
    return len(fields)==3 and "RTX PRO 6000" in fields[0] and fields[1].strip()=="12.0" and int(fields[2])>=90000
def wait_free():
    for i in range(12):
        if gpu_free():return
        time.sleep(5)
    raise RuntimeError("GPU not free after preceding worker; refuse overlapping load")
save()
active=None
try:
    for mode in modes:
        wait_free()
        report=work/(mode+".json");log=work/(mode+".log")
        assert not report.exists() and not log.exists()
        row=dict(mode=mode,status="running",started_unix=time.time());status["runs"].append(row);save()
        E["VLLM_BATCH_INVARIANT"]="0" if mode=="off_eager" else "1"
        with log.open("x",encoding="utf-8") as out:
            active=subprocess.Popen([str(env/"bin/python"),str(probe),str(overlays[5 if mode=="bi_graph" else 4]),str(plan),str(report),mode],
                env=E,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        row["worker_pid"]=active.pid;save()
        print("PERF_MODE_STARTED",mode,active.pid,flush=True)
        started=time.monotonic()
        while active.poll() is None:
            if time.monotonic()-started>1800:
                os.killpg(active.pid,signal.SIGTERM)
                try:active.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(active.pid,signal.SIGKILL);active.wait(timeout=10)
                row["timed_out"]=True
                break
            time.sleep(5)
        row.update(returncode=active.returncode,finished_unix=time.time(),elapsed_seconds=time.monotonic()-started)
        active=None
        if report.is_file():
            d=json.loads(report.read_bytes())
            row.update(report_sha256=sha(report),report_status=d.get("status"),completed_timed=d.get("completed_timed",0))
        row["status"]="completed" if row["returncode"]==0 and row.get("report_status")=="completed" else "failed"
        save();print("PERF_MODE_FINISHED",mode,row["status"],row.get("completed_timed"),flush=True)
    status["status"]="completed" if all(r["status"]=="completed" for r in status["runs"]) else "partial_failure"
except Exception as e:
    status["status"]="error";status["error"]=type(e).__name__+": "+str(e)
    traceback.print_exc()
    raise
finally:
    if active is not None and active.poll() is None:
        os.killpg(active.pid,signal.SIGTERM)
        try:active.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(active.pid,signal.SIGKILL);active.wait(timeout=10)
    status["finished_unix"]=time.time();save()
print("PERF_SUITE_END",status["status"],flush=True)
