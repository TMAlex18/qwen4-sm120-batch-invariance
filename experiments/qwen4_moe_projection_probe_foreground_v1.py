"""Run the actual shared/router projection probe after the passing actual MoE gate."""
import argparse,fcntl,os,signal,subprocess,time
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
import qwen4_threshold_regression_foreground_v3 as previous
def run(uuid,boot,worker_sha,prior_validation_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    worker=stage/"qwen4_moe_projection_probe_v1.py";plan=stage/"qwen4_warmed_performance_plan_v1.json"
    work=root/"baseline/qwen4-moe-projection-probe-v1"
    assert fg.sha(worker)==worker_sha and fg.sha(plan)==fg.PLAN_SHA
    assert fg.sha(stage/"qwen4_warmed_performance_v1.py")==fg.PROBE_SHA
    assert fg.sha(stage/"qwen4_budget258_performance_v1.py")=="1d39350acd0250da5a2eaaa0f8037aff4ce86ac52b8d09baba4f396b1a48defb"
    selection=stage/"qwen4_reprofile_plan_v2.json"
    assert fg.sha(selection)=="7e20267e3ec5de155f0eb97df6c7fd5b5cbf9f6a4cddb672c4d6a03a8abc0555"
    assert fg.sha(stage/"qwen4_component_reprofile_v2.py")=="f0294a4e82cb8741d825562acaee342f7fa27e89ce119b685cb5c2855028b5f7"
    assert fg.sha(stage/"qwen4_threshold_regression_foreground_v3.py")=="dddefac78d721c23ca002ba505e59987e3d52213346c52f4d5131c2de12cdf45"
    assert prior_validation_sha=="a3fbae45ebb1f9c7dce5015ef5e8a730e432a272dcecc63581b97c8a6be1290f"
    assert fg.sha(stage/"qwen4_moe_actual_probe_v1.py")=="eda7940f6ae3e904e93680aadae9cd04d1817909df9614fcb04e0498fb5ae9d4"
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity();assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        prior=root/"baseline/qwen4-moe-actual-probe-v1";j=fg.load(prior/"journal.json")
        assert j["identity"]==identity and j["status"]=="completed" and j["returncode"]==0 and j["fixture_count"]==27
        prior_sha="2eeda6dee4acfa66b82844156e8fac308b65f2ce1072dea9dfd6461f2efc374a"
        assert fg.sha(prior/"report.json")==j["report_sha256"]==prior_sha
        assert fg.sha(prior/"worker.log")==j["log_sha256"]
        assert not work.exists(),"existing performance arm; inspect"
        overlay=previous.stage_overlay(stage);work.mkdir()
        journal=work/"journal.json";report=work/"report.json";log=work/"worker.log"
        d=dict(schema=1,status="running",identity=identity,budget=258,prior_moe_validation_sha256=prior_validation_sha,prior_moe_report_sha256=prior_sha,started_unix=time.time());row=d
        fg.save(journal,d)
        cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],CUDA_HOME=str(cuda),
            LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_USE_BREAKABLE_CUDAGRAPH="0",VLLM_BATCH_INVARIANT="1")
        proc=None;rc=-1;start=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf8") as f:
                proc=subprocess.Popen([str(env/"bin/python"),str(worker),str(overlay),str(plan),str(report),"bi_eager",str(selection)],env=E,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            row["worker_pid"]=proc.pid;fg.save(journal,d);print("MOE_PROJECTION_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-start>2400:row["timed_out"]=True;raise TimeoutError("projection probe deadline")
                with log.open(encoding="utf8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith(("MOE_","PROJECTION_","PERF_ENGINE_READY"))]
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
                r=fg.load(report);row.update(report_sha256=fg.sha(report),report_status=r.get("status"),fixture_count=len(r.get("fixtures",[])))
            if log.is_file():row["log_sha256"]=fg.sha(log)
            ok=rc==0 and row.get("report_status")=="completed" and row.get("fixture_count")==27 and "log_sha256" in row and not row.get("timed_out",False)
            row["status"]=d["status"]="completed" if ok else "failed"
            fg.save(journal,d);print("MOE_PROJECTION_FINISHED",d["status"],row.get("fixture_count"),flush=True)
        assert ok,"incomplete projection probe; preserve evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("uuid");p.add_argument("boot");p.add_argument("worker_sha");p.add_argument("prior_validation_sha")
    a=p.parse_args();run(a.uuid,a.boot,a.worker_sha,a.prior_validation_sha)
