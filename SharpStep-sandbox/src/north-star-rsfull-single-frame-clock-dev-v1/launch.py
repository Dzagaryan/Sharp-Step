"""Хранит все назначения, в том числе случаи отсутствия заблаговременной коррекции."""
import datetime,fcntl,json,os,subprocess
from common_clock import ROOT,read,probes

PY="/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python"
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()+"\n"


def run():
    d=read(ROOT/"design.json")
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1")
    for k,f in (("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")):
        env[k]="/tmp/sharpstep-gs-phys-shard-0/"+f
    with (ROOT.parent/"north-star-window-live-v1/station.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in ("registration","implementation"):
            subprocess.run(["sha256sum","--quiet","-c",tag+".sha256"],check=True,cwd=ROOT)
        for rid,arm in d["assignments"]:
            out=ROOT/"cases"/f"{rid}-{arm}";out.mkdir(parents=True,exist_ok=True)
            if (out/"finished.txt").exists() or (out/"event-absent.txt").exists():continue
            assert not (out/"started.txt").exists()
            if (arm.startswith("e") or arm=="pc") and probes(rid,d)[1] is None:
                (out/"event-absent.txt").write_text("Первого штатного срабатывания в зарегистрированном диапазоне нет.\n");continue
            (out/"started.txt").write_text(utc())
            with (out/"runtime.log").open("w") as log:
                ret=subprocess.run(["taskset","-c","8,9",PY,"-Bu","native.py",rid,arm,"cases"],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if ret.returncode:
                (out/"failed.txt").write_text(str(ret.returncode));raise RuntimeError((rid,arm))
            assert (out/"ingress.json").is_file() and (out/"vision/adc14.npy").is_file()
            (out/"finished.txt").write_text(utc())
    (ROOT/"station-released-utc.txt").write_text(utc())


if __name__=="__main__":run()
