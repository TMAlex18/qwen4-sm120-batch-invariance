"""Run one foreground diagnostic arm; never alter the accepted benchmark."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
import qwen4_threshold_regression_foreground_v3 as eager_stage
import qwen4_threshold_graph_regression_foreground_v1 as graph_stage
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(path,d):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(path)
def run(mode,expected_uuid,expected_boot,worker_sha):
    modes=["bi_eager","bi_graph","off_eager"]
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    work=root/"baseline/qwen4-component-reprofile-v2"
    worker=stage/"qwen4_component_reprofile_v2.py";selection=stage/"qwen4_reprofile_plan_v2.json"
    parent=stage/"qwen4_warmed_performance_v1.py";plan=stage/"qwen4_warmed_performance_plan_v1.json"
    assert sha(worker)==worker_sha
    assert sha(stage/"qwen4_budget258_performance_v1.py")=="1d39350acd0250da5a2eaaa0f8037aff4ce86ac52b8d09baba4f396b1a48defb"
    assert sha(stage/"qwen4_threshold_regression_foreground_v3.py")=="dddefac78d721c23ca002ba505e59987e3d52213346c52f4d5131c2de12cdf45"
    assert sha(stage/"qwen4_threshold_graph_regression_foreground_v1.py")=="8c437a60a9e74cb8b924f3814e0d9702abe0557dfca055c800930c623dbe833d"
    assert sha(parent)=="0794876fe12ee0e59d4487c6997f16cbfd5b1ccb132a2e907c1bb57e381174fd"
    assert sha(plan)=="5160586ffc92d247bcf27e5cff78b8bb33b690fbcda36038fc175eb5fc869e56"
    assert sha(selection)=="7e20267e3ec5de155f0eb97df6c7fd5b5cbf9f6a4cddb672c4d6a03a8abc0555"
    assert len(list(Path("/content/Qwen4-35B-A3B").glob("*.safetensors")))==33
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity()
        assert identity["gpu_uuid"]==expected_uuid and identity["boot_id"]==expected_boot
        for folder,filename,h in (
            ("qwen4-threshold-performance-v1","bi_eager.json","b5c872722ea5913e4cedce428840160c67796d332c8a0394bcc9e1c44bdbdd77"),
            ("qwen4-threshold-graph-performance-v1","bi_graph.json","41638efd5e46d0f8d53701701976b630c404ddb03f453384c9ffa51f0fb8dea1")):
            p=root/"baseline"/folder;ref=fg.load(p/"journal.json")
            assert ref["identity"]==identity and ref["status"]=="completed" and ref["run"]["returncode"]==0 and ref["run"]["completed_timed"]==70
            assert sha(p/filename)==ref["run"]["report_sha256"]==h
        journal=work/"journal.json"
        if not work.exists():
            assert mode==modes[0];work.mkdir()
            save(journal,dict(schema=2,identity=identity,status="ready",modes=modes,plan_sha256=sha(selection),runs=[]))
        d=json.loads(journal.read_bytes());assert d["identity"]==identity and d["status"]=="ready"
        assert mode==modes[len(d["runs"])]
        for row in d["runs"]:
            assert row["status"]=="completed" and sha(work/(row["mode"]+".json"))==row["report_sha256"] and sha(work/(row["mode"]+".log"))==row["log_sha256"]
        report=work/(mode+".json");log=work/(mode+".log");assert not report.exists() and not log.exists()
        overlay=fg.stage_overlay(stage,4) if mode=="off_eager" else (eager_stage.stage_overlay(stage) if mode=="bi_eager" else graph_stage.stage_overlay(stage))
        cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],
            CUDA_HOME=str(cuda),LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",
            LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",
            VLLM_USE_BREAKABLE_CUDAGRAPH="0",VLLM_BATCH_INVARIANT="0" if mode=="off_eager" else "1")
        row=dict(mode=mode,status="running",started_unix=time.time());d["runs"].append(row);d["status"]="running";save(journal,d)
        proc=None;rc=-1;started=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf-8") as f:
                proc=subprocess.Popen([str(env/"bin/python"),str(worker),str(overlay),str(plan),str(report),mode,str(selection)],
                    stdout=f,stderr=subprocess.STDOUT,env=E,start_new_session=True)
            row["worker_pid"]=proc.pid;save(journal,d)
            print("PROFILE_FOREGROUND_STARTED",mode,proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-started>1800:raise TimeoutError("profile arm deadline")
                with log.open(encoding="utf-8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith(("PROFILE_","PERF_ENGINE_READY","COMPONENT_PROFILE_"))]
                if lines:print("\n".join(lines[-20:]),flush=True)
                time.sleep(5)
            rc=proc.returncode
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
                rc=proc.returncode
            row.update(returncode=rc,elapsed_seconds=time.monotonic()-started,finished_unix=time.time())
            if report.is_file():
                r=json.loads(report.read_bytes())
                row.update(report_sha256=sha(report),profile_count=len(r.get("profile_results",[])),report_status=r.get("status"))
            if log.is_file():row["log_sha256"]=sha(log)
            ok=rc==0 and row.get("profile_count")==16 and row.get("report_status")=="completed" and "log_sha256" in row
            row["status"]="completed" if ok else "failed"
            d["status"]="completed" if ok and mode==modes[-1] else "ready" if ok else "failed"
            save(journal,d)
            print("PROFILE_ARM_FINISHED",mode,row["status"],flush=True)
        assert ok,"profile failed; inspect saved evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("bi_eager","bi_graph","off_eager"))
    p.add_argument("gpu_uuid");p.add_argument("boot_id");p.add_argument("worker_sha");a=p.parse_args()
    run(a.mode,a.gpu_uuid,a.boot_id,a.worker_sha)
