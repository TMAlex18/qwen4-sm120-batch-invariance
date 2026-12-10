"""One foreground 258-token Eager arm; preserve existing reference artifacts."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg

def run(uuid,boot,worker_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    work=root/"baseline/qwen4-budget258-performance-v1"
    worker=stage/"qwen4_budget258_performance_v1.py"
    parent=stage/"qwen4_warmed_performance_v1.py";plan=stage/"qwen4_warmed_performance_plan_v1.json"
    assert fg.sha(worker)==worker_sha and fg.sha(parent)==fg.PROBE_SHA and fg.sha(plan)==fg.PLAN_SHA
    assert len(list(Path("/content/Qwen4-35B-A3B").glob("*.safetensors")))==33
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity()
        assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        assert not work.exists(),"existing budget experiment; inspect"
        overlay=fg.stage_overlay(stage,4)
        work.mkdir()
        journal=work/"journal.json";report=work/"bi_eager.json";log=work/"bi_eager.log"
        row=dict(mode="bi_eager",status="running",started_unix=time.time())
        d=dict(schema=1,budget=258,identity=identity,status="running",run=row)
        fg.save(journal,d)
        cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],
            CUDA_HOME=str(cuda),LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",
            LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_BREAKABLE_CUDAGRAPH="0",
            VLLM_BATCH_INVARIANT="1")
        proc=None;rc=-1;started=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf8") as f:
                proc=subprocess.Popen([str(env/"bin/python"),str(worker),str(overlay),str(plan),str(report),"bi_eager"],
                    env=E,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            row["worker_pid"]=proc.pid;fg.save(journal,d)
            print("BUDGET258_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-started>1800:
                    row["timed_out"]=True
                    raise TimeoutError("budget arm deadline")
                with log.open(encoding="utf8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith(("PERF_ENGINE_READY","PERF_WARM","PERF_TIMED","PERF_DONE"))]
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
                r=fg.load(report)
                row.update(report_sha256=fg.sha(report),report_status=r.get("status"),completed_timed=r.get("completed_timed",0))
            if log.is_file():row["log_sha256"]=fg.sha(log)
            ok=not row.get("timed_out",False) and rc==0 and row.get("report_status")=="completed" and row.get("completed_timed")==70 and "log_sha256" in row
            row["status"]=d["status"]="completed" if ok else "failed"
            fg.save(journal,d)
            print("BUDGET258_FINISHED",d["status"],row.get("completed_timed"),flush=True)
        assert ok,"failed budget arm; preserve evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("gpu_uuid");p.add_argument("boot_id");p.add_argument("worker_sha")
    a=p.parse_args();run(a.gpu_uuid,a.boot_id,a.worker_sha)
