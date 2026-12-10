"""One bounded foreground regression, gated on the completed budget experiment."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
PARENT_SHA="17ccade2ac96d9f2c7272b956ce057079f63cb99d2fa073f7efef8e1045c4bfa"
CASES_SHA="08f294ce0afb1caeda1daac50b7200ae588a1b983e0176f7ca6848b80e6bef56"
PLAN_SHA="d36d2ad57598df5da159d83b8bf308f95a45e865dfa056aaf31d64cd5b892907"
def run(uuid,boot,worker_sha,performance_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    work=root/"baseline/qwen4-budget258-regression-v1"
    previous=root/"baseline/qwen4-budget258-performance-v1"
    worker=stage/"qwen4_budget258_regression_v1.py"
    parent=stage/"qwen4_full_bi_v4_regression_v1.py"
    cases=stage/"qwen4_budget258_regression_cases.json"
    plan=stage/"qwen4_v4_regression_plan_v1.json"
    assert fg.sha(worker)==worker_sha and fg.sha(parent)==PARENT_SHA
    assert fg.sha(cases)==CASES_SHA and fg.sha(plan)==PLAN_SHA
    assert len(list(Path("/content/Qwen4-35B-A3B").glob("*.safetensors")))==33
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity()
        assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        prev=fg.load(previous/"journal.json")
        assert prev["status"]=="completed" and prev["identity"]==identity and prev["budget"]==258
        assert prev["run"]["returncode"]==0 and prev["run"]["completed_timed"]==70
        assert fg.sha(previous/"bi_eager.json")==prev["run"]["report_sha256"]==performance_sha
        assert fg.sha(previous/"bi_eager.log")==prev["run"]["log_sha256"]
        assert not work.exists(),"existing regression; inspect, do not overwrite"
        overlay=fg.stage_overlay(stage,4)
        work.mkdir()
        journal=work/"journal.json";report=work/"report.json";records=work/"report_records.jsonl";log=work/"worker.log"
        d=dict(schema=1,budget=258,identity=identity,status="running",
               performance_report_sha256=performance_sha,started_unix=time.time())
        fg.save(journal,d)
        cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],
            CUDA_HOME=str(cuda),LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",
            LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_BREAKABLE_CUDAGRAPH="0",VLLM_BATCH_INVARIANT="1")
        proc=None;rc=-1;started=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf8") as f:
                proc=subprocess.Popen([str(env/"bin/python"),str(worker),str(overlay),str(cases),str(report),str(plan)],
                    env=E,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            d["worker_pid"]=proc.pid;fg.save(journal,d)
            print("BUDGET258_REGRESSION_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-started>2700:
                    d["timed_out"]=True
                    raise TimeoutError("regression deadline")
                with log.open(encoding="utf8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith(("BI_ENGINE_READY","V4_REGRESSION_PROGRESS","V4_REGRESSION_DONE"))]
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
            d.update(returncode=rc,elapsed_seconds=time.monotonic()-started,finished_unix=time.time())
            if report.is_file():
                r=fg.load(report)
                d.update(report_sha256=fg.sha(report),report_status=r.get("status"),completed_calls=r.get("completed_calls",0))
            if records.is_file():d["records_sha256"]=fg.sha(records)
            if log.is_file():d["log_sha256"]=fg.sha(log)
            ok=not d.get("timed_out",False) and rc==0 and d.get("report_status")=="completed" and d.get("completed_calls")==583 and "records_sha256" in d and "log_sha256" in d
            d["status"]="completed" if ok else "failed"
            fg.save(journal,d)
            print("BUDGET258_REGRESSION_FINISHED",d["status"],d.get("completed_calls"),flush=True)
        assert ok,"regression incomplete; preserve evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("gpu_uuid");p.add_argument("boot_id");p.add_argument("worker_sha");p.add_argument("performance_sha")
    a=p.parse_args();run(a.gpu_uuid,a.boot_id,a.worker_sha,a.performance_sha)
