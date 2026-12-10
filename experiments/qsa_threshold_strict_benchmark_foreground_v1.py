"""One bounded foreground paired strict threshold Top-K benchmark."""
import argparse,fcntl,os,signal,subprocess,time
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
def run(uuid,boot,worker_sha,prior_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage")
    env=root/"vllm-env";worker=stage/"qsa_threshold_strict_benchmark_v1.py"
    work=root/"baseline/qsa-threshold-strict-benchmark-v1";prior=root/"baseline/qsa-threshold-joint-probe-v1"
    assert fg.sha(worker)==worker_sha
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity()
        assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        previous=fg.load(prior/"journal.json")
        assert previous["status"]=="completed" and previous["identity"]==identity and previous["returncode"]==0
        assert fg.sha(prior/"report.json")==previous["report_sha256"]==prior_sha
        assert not work.exists(),"existing isolation probe; inspect first"
        work.mkdir();journal=work/"journal.json";report=work/"report.json";log=work/"worker.log"
        d=dict(schema=1,status="running",identity=identity,prior_report_sha256=prior_sha,started_unix=time.time())
        fg.save(journal,d)
        cuda=env/"lib/python3.13/site-packages/nvidia/cu13";lib=cuda/"lib"
        E=dict(os.environ,PATH=str(env/"bin")+":"+str(cuda/"bin")+":"+os.environ["PATH"],CUDA_HOME=str(cuda),
            LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia",LD_LIBRARY_PATH=str(lib)+":/usr/lib64-nvidia:"+os.environ.get("LD_LIBRARY_PATH",""),
            PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",VLLM_ENABLE_V1_MULTIPROCESSING="0",VLLM_BATCH_INVARIANT="1")
        proc=None;rc=-1;start=time.monotonic();pos=0
        try:
            with log.open("x",encoding="utf8") as f:
                proc=subprocess.Popen([str(env/"bin/python"),str(worker),str(report),str(stage/"qwen4_bi_qsa_threshold_probe.py"),str(stage/"qwen4_bi_qsa_topk.py"),str(stage/"qsa_threshold_bench_plan_v1.json"),"f8909ffa53efc42b759f81d4012ba54c2e837c68b727cf24bd5668c45b50ab9e",str(stage/"qwen4_bi_qsa_threshold_safe.py")],env=E,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            d["worker_pid"]=proc.pid;fg.save(journal,d)
            print("TOPK_STRICT_BENCH_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-start>900:d["timed_out"]=True;raise TimeoutError("isolation deadline")
                with log.open(encoding="utf8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith(("TOPK_EAGER","TOPK_GRAPH","TOPK_STRICT_BENCH_"))]
                if lines:print("\n".join(lines[-30:]),flush=True)
                time.sleep(3)
            rc=proc.returncode
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=10)
                rc=proc.returncode
            d.update(returncode=rc,elapsed_seconds=time.monotonic()-start,finished_unix=time.time())
            if report.is_file():d.update(report_sha256=fg.sha(report),report_status=fg.load(report).get("status"))
            if log.is_file():d["log_sha256"]=fg.sha(log)
            ok=rc==0 and d.get("report_status")=="completed" and not d.get("timed_out",False) and "log_sha256" in d
            d["status"]="completed" if ok else "failed";fg.save(journal,d)
            print("TOPK_STRICT_BENCH_FINISHED",d["status"],flush=True)
        assert ok,"incomplete isolation probe; preserve evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("uuid");p.add_argument("boot");p.add_argument("worker_sha");p.add_argument("prior_sha")
    a=p.parse_args();run(a.uuid,a.boot,a.worker_sha,a.prior_sha)
