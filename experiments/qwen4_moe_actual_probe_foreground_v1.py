"""Run the actual MoE probe after the complete component reprofile."""
import argparse,fcntl,os,signal,subprocess,time
from pathlib import Path
import qwen4_warmed_performance_foreground_v2 as fg
import qwen4_threshold_regression_foreground_v3 as previous
def run(uuid,boot,worker_sha,reprofile_sha):
    root=Path("/content/qwen4-tools");stage=Path("/content/g4-restore-stage");env=root/"vllm-env"
    worker=stage/"qwen4_moe_actual_probe_v1.py";plan=stage/"qwen4_warmed_performance_plan_v1.json"
    work=root/"baseline/qwen4-moe-actual-probe-v1"
    assert fg.sha(worker)==worker_sha and fg.sha(plan)==fg.PLAN_SHA
    assert fg.sha(stage/"qwen4_warmed_performance_v1.py")==fg.PROBE_SHA
    assert fg.sha(stage/"qwen4_budget258_performance_v1.py")=="1d39350acd0250da5a2eaaa0f8037aff4ce86ac52b8d09baba4f396b1a48defb"
    selection=stage/"qwen4_reprofile_plan_v2.json"
    assert fg.sha(selection)=="7e20267e3ec5de155f0eb97df6c7fd5b5cbf9f6a4cddb672c4d6a03a8abc0555"
    assert fg.sha(stage/"qwen4_component_reprofile_v2.py")=="f0294a4e82cb8741d825562acaee342f7fa27e89ce119b685cb5c2855028b5f7"
    assert fg.sha(stage/"qwen4_threshold_regression_foreground_v3.py")=="dddefac78d721c23ca002ba505e59987e3d52213346c52f4d5131c2de12cdf45"
    assert reprofile_sha=="1da25a037caddcd5540d1867c378dc7e8554571d7ab685a31200141c3669eabc"
    with (root/"baseline/.warmed-performance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=fg.device_identity();assert identity["gpu_uuid"]==uuid and identity["boot_id"]==boot
        p=root/"baseline/qwen4-component-reprofile-v2";j=fg.load(p/"journal.json")
        assert j["identity"]==identity and j["status"]=="completed" and j["schema"]==2 and j["plan_sha256"]==fg.sha(selection)
        assert [r["mode"] for r in j["runs"]]==["bi_eager","bi_graph","off_eager"]
        pinned=["72afcb95861df4f9181ff2192700e0b0702d855df20cc7909c0b1c2b12ceccc6","b9822bafbb39914e1cfc81af4414c0a1d6ec7efd6ffc73be33448881aa2b3662","64973cc29ff8ca616ce51aef63016fa45157bb77969fee50e40866f6370b6ab4"]
        for r,h in zip(j["runs"],pinned):
            assert r["status"]=="completed" and r["returncode"]==0 and r["profile_count"]==16
            assert fg.sha(p/(r["mode"]+".json"))==r["report_sha256"]==h
            assert fg.sha(p/(r["mode"]+".log"))==r["log_sha256"]
        prior=root/"baseline/qwen4-threshold-performance-v1";old=fg.load(prior/"journal.json")
        ref_sha="b5c872722ea5913e4cedce428840160c67796d332c8a0394bcc9e1c44bdbdd77"
        assert old["status"]=="completed" and old["identity"]==identity and fg.sha(prior/"bi_eager.json")==old["run"]["report_sha256"]==ref_sha
        assert not work.exists(),"existing performance arm; inspect"
        overlay=previous.stage_overlay(stage);work.mkdir()
        journal=work/"journal.json";report=work/"report.json";log=work/"worker.log"
        d=dict(schema=1,status="running",identity=identity,budget=258,reprofile_validation_sha256=reprofile_sha,reference_performance_sha256=ref_sha,started_unix=time.time());row=d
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
            row["worker_pid"]=proc.pid;fg.save(journal,d);print("MOE_PROBE_STARTED",proc.pid,flush=True)
            while proc.poll() is None:
                if time.monotonic()-start>2400:row["timed_out"]=True;raise TimeoutError("MoE probe deadline")
                with log.open(encoding="utf8",errors="replace") as f:
                    f.seek(pos);chunk=f.read();pos=f.tell()
                lines=[l for l in chunk.splitlines() if l.startswith(("MOE_","PERF_ENGINE_READY"))]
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
            fg.save(journal,d);print("MOE_PROBE_FINISHED",d["status"],row.get("fixture_count"),flush=True)
        assert ok,"incomplete MoE probe; preserve evidence"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("uuid");p.add_argument("boot");p.add_argument("worker_sha");p.add_argument("reprofile_sha")
    a=p.parse_args();run(a.uuid,a.boot,a.worker_sha,a.reprofile_sha)
