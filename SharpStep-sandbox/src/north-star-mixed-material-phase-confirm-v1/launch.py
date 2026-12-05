"""Запуск всех назначений на станции, последовательно, без чтения семантических исходов."""
import datetime
import fcntl
import json
import os
import subprocess
from pathlib import Path

R=Path(__file__).resolve().parent
PY="/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python"


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()+"\n"


def run():
    d=json.loads((R/"design.json").read_text())
    assert (R.parent/"north-star-native-modality-control-dev-v1/pilot-station-released.txt").is_file()
    assert not json.loads((R.parent/"north-star-native-modality-control-dev-v1/pilot-gate.json").read_text())["passed"]
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
             OMNI_KIT_ACCEPT_EULA="YES",PYTHONDONTWRITEBYTECODE="1")
    cache="/tmp/sharpstep-gs-phys-shard-0"
    for key,folder in (("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),
                       ("XDG_STATE_HOME","state"),("WARP_CACHE_PATH","warp")):
        env[key]=f"{cache}/{folder}"
    with (R.parent/"north-star-window-live-v1/station.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("registration","implementation"):
            subprocess.run(["sha256sum","--quiet","-c",name+".sha256"],cwd=R,check=True)
        for row in d["assignments"]:
            out=R/"cases"/"-".join(row);out.mkdir(parents=True,exist_ok=True)
            assert not (out/"started.txt").exists()
            (out/"started.txt").write_text(utc())
            with (out/"runtime.log").open("w") as log:
                p=subprocess.run(["taskset","-c","8,9",PY,"-Bu","native.py",*row,"cases"],
                                 cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
            if p.returncode:
                (out/"failed.txt").write_text(str(p.returncode));raise RuntimeError(out)
            assert (out/"material-witness.json").is_file() and (out/"actors.npz").is_file() and (out/"vision/adc14.npy").is_file()
            (out/"finished.txt").write_text(utc())
    (R/"station-released-utc.txt").write_text(utc())


if __name__=="__main__":
    run()
