from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import product
import argparse
import os
import json
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"pointing-model/optimized"
WRAPPER=HERE.parents[2]/"control_gs/run_single_sim.sh"
BASE={"visual":"learn_visual","imu":"learn_gyro","geometry":"gyro_visual"}
CORES=("3,5","7,9","11,13","15,17")

def design(phase):
    dest=HERE/phase;dest.mkdir(exist_ok=True)
    source=json.loads((OLD/"design.json").read_text())
    if phase=="dev":
        clips=source["clips"][:6]
        arms=["-".join((kind,str(g),str(d))) for kind,g,d in product(BASE,(24,48,72),(0,60))]
    else:
        source=json.loads((dest/"design.json").read_text())
        clips=source["clips"];arms=source["arms"]
    assert len(set((s["surface"],s["profile"]) for s in clips))==6
    source.update(clips=clips,arms=arms)
    content=json.dumps(source,indent=1)+"\n"
    path=dest/"design.json"
    if not path.exists():
        path.write_text(content)
    else:
        assert json.loads(path.read_text())==source
    return dest,clips,arms

def lane(data):
    index,dest,jobs=data
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    for key,arm in jobs:
        out=dest/"runs"/key/arm
        if dest.name=="dev" and arm.endswith("-24-0"):
            parent=OLD/"runs"/key/BASE[arm.split("-")[0]]
            assert (parent/"metrics.json").exists()
            out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():
                out.symlink_to(os.path.relpath(parent,out.parent),target_is_directory=True)
        elif not (out/"vision/pointing.json").exists():
            out.mkdir(parents=True,exist_ok=True)
            cmd=["taskset","-c",CORES[index],"bash",str(WRAPPER),str(HERE/"native.py"),"--clip",key,"--mode",arm,
                 "--output",str(out),"--design",str(dest/"design.json")]
            with (out/"sim.log").open("a") as f:
                subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
        print("committed",key,arm,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["dev","test"])
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    dest,clips,arms=design(a.stage)
    jobs=[(s["clip_id"],arm) for s in clips for arm in arms]
    np.random.default_rng(184990).shuffle(jobs)
    if not a.prepare:
        with ThreadPoolExecutor(len(CORES)) as pool:
            list(pool.map(lane,[(i,dest,jobs[i::len(CORES)]) for i in range(len(CORES))]))
