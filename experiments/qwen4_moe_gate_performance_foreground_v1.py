"""Run the warmed MoE gate benchmark after the complete numerical gate."""
import argparse,fcntl,os,signal,subprocess,time
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
import qwen4_moe_gate_regression_foreground_v1 as previous
def run(uuid,boot,worker_sha,regression_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    worker=stage/"qwen4_moe_gate_performance_v1.py";plan=stage/"qwen4_warmed_performance_plan_v1.json"
    work=root/"baseline/qwen4-moe-gate-performance-v1"
    assert fg.sha(worker)==worker_sha and fg.sha(plan)==fg.PLAN_SHA
    assert fg.sha(stage/"qwen4_warmed_performance_v1.py")==fg.PROBE_SHA
    assert fg.sha(stage/"qwen4_budget258_performance_v1.py")=="1d39350acd0250da5a2eaaa0f8037aff4ce86ac52b8d09baba4f396b1a48defb"
    assert fg.sha(stage/"qwen4_hc_down_regression_v1.py")=="d877c18c3a3781a199e71c6463e25e4caf5153c39b07aa1510bc6da1d8f24e0a"
    assert fg.sha(stage/"qwen4_hc_down_performance_v1.py")=="127cb9adfef852b5cc74ff9003491b1bd6f004c897f7bac834bf6d680c2ff468"
    assert fg.sha(stage/"qwen4_threshold_regression_v3.py")=="8bb4b3f15004e1a9a5b4a99ef55ff73a5aebfeedce5be992aea3c0ac9d561134"
    assert fg.sha(stage/"qwen4_threshold_performance_v1.py")=="8791006819118a5e71367dc2caba2cdbcb0c169849e55c7506692eb8826f2dab"
    assert fg.sha(stage/"qwen4_moe_gate_regression_v1.py")=="06b2ed05a1862dffffb5022e75002397d9cf08a9d157c98039ff147ff43e982b"
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity();assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        p=root/"baseline/qwen4-moe-gate-regression-v1";old=fg.load(p/"journal.json")
        assert old["identity"]==identity and old["status"]=="completed" and old["returncode"]==0 and old["completed_calls"]==583
        assert fg.sha(p/"report.json")==old["report_sha256"]==regression_sha
        assert fg.sha(p/"report_records.jsonl")==old["records_sha256"] and fg.sha(p/"worker.log")==old["log_sha256"]
        ref=root/"baseline/qwen4-threshold-performance-v1";r=fg.load(ref/"journal.json")
        assert r["status"]=="completed" and r["identity"]==identity and r["run"]["returncode"]==0
        assert fg.sha(ref/"bi_eager.json")==r["run"]["report_sha256"]=="b5c872722ea5913e4cedce428840160c67796d332c8a0394bcc9e1c44bdbdd77"
        assert fg.sha(ref/"bi_eager.log")==r["run"]["log_sha256"]
        assert not work.exists(),"existing performance arm; inspect"
        overlay=previous.stage_overlay(stage);work.mkdir()
        journal=work/"journal.json";report=work/"bi_eager.json";log=work/"bi_eager.log"
        row=dict(mode="bi_eager",status="running",started_unix=time.time())
        d=dict(schema=1,status="running",identity=identity,budget=258,regression_report_sha256=regression_sha,run=row)
        fg.save(journal,d)
        cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],CUDA_HOME=str(cuda),
            LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_BREAKABLE_CUDAGRAPH="0",VLLM_BATCH_INVARIANT="1")
        proc=None;rc=-1;start=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf8") as f:
                proc=subprocess.Popen([str(env/"bin/python"),str(worker),str(overlay),str(plan),str(report),"bi_eager"],env=E,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            row["worker_pid"]=proc.pid;fg.save(journal,d);print("MOE_GATE_PERF_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-start>1800:row["timed_out"]=True;raise TimeoutError("HC performance deadline")
                with log.open(encoding="utf8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith("PERF_")]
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
            row.update(returncode=rc,elapsed_seconds=time.monotonic()-start,finished_unix=time.time())
            if report.is_file():
                r=fg.load(report);row.update(report_sha256=fg.sha(report),report_status=r.get("status"),completed_timed=r.get("completed_timed",0))
            if log.is_file():row["log_sha256"]=fg.sha(log)
            ok=rc==0 and row.get("report_status")=="completed" and row.get("completed_timed")==70 and "log_sha256" in row and not row.get("timed_out",False)
            row["status"]=d["status"]="completed" if ok else "failed"
            fg.save(journal,d);print("MOE_GATE_PERF_FINISHED",d["status"],row.get("completed_timed"),flush=True)
        assert ok,"incomplete performance arm; preserve evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("uuid");p.add_argument("boot");p.add_argument("worker_sha");p.add_argument("regression_sha")
    a=p.parse_args();run(a.uuid,a.boot,a.worker_sha,a.regression_sha)
