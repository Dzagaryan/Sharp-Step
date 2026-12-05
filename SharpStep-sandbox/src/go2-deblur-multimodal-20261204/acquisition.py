"""Generate new, paired Go2 trajectories, using the existing packet and PhysX recorder."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
SOURCE = RUNS / "north-star-fast-turn-preview-physics-dev-v1/native.py"
MASTER = 641204

def design():
    template = json.loads((RUNS / "sharpstep-campaign-20261128/forecast-confirm/design.json").read_text())
    out = {k:template[k] for k in ("width","height","fps","sample_hz","control_hz","warmup_s","duration_s",
                                     "camera_offset_m","observer_transport_ms","subframes","light_electrons_per_white_8ms","frames")}
    rng = np.random.default_rng(MASTER)
    clips = []
    for i, world in enumerate(rng.choice(np.arange(630100000,630190000),18,replace=False)):
        family = f"new-{i+1:02}"
        split = "validation" if i < 6 else "test"
        onset = 1.64 + .04 * (i % 3)
        speed = float(rng.uniform(.36,.52))
        yaw = float(rng.uniform(.70,.96)) * (-1 if i%2 else 1)
        pose = dict(zip(("x","y","yaw"), map(float,rng.uniform([-.3,-.3,-.2],[.3,.3,.2]))))
        schedule = [[-2,0,0,0],[.32,0,0,0],[.74,speed,0,0],[3.3,speed,0,0],[4.30,0,0,0],[5,0,0,0]]
        for mode, value in (("walk",0.),("turn",yaw)):
            clips.append(dict(clip_id=family+"-"+mode,family=family,split=split,seed=int(world),scene_seed=int(world)+1000000,
                              surface=("flat","wave","uneven")[i%3],profile=mode,branch=mode,heading_target=None,
                              initial_pose=pose,command_waypoints=schedule,
                              packet=dict(plan_id=0,issued_sim_s=round(onset-.06,2),apply_sim_s=round(onset,2),
                                          end_sim_s=round(onset+.80,2),yaw_rad_s=value)))
    out.update(master_seed=MASTER,clips=clips)
    p=HERE/"design.json"
    serial=json.dumps(out,indent=2)+"\n"
    if p.exists() and p.read_text()!=serial:
        raise ValueError("Existing acquisition design differs")
    if not p.exists(): p.write_text(serial)
    return clips

def collect(clip,output):
    spec=importlib.util.spec_from_file_location("fork_go2",SOURCE)
    native=importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
    native.ROOT=HERE
    native.run(clip,output)

def verify(output):
    with np.load(output/"physics/trajectory.npz") as z:
        assert len(z["time_s"])==1001 and np.isfinite(z["camera_position_m"]).all()
    wire=json.loads((output/"wire.json").read_text())["events"]
    assert {e["kind"] for e in wire}=={"issued","observer","motor"}
    assert len({e["sha256"] for e in wire})==1

def lane(args):
    lane_id, clips = args
    allowed=sorted(os.sched_getaffinity(0))
    cores=",".join(str(allowed[(lane_id*3+i)%len(allowed)]) for i in range(3))
    env=dict(os.environ,OMNI_KIT_ACCEPT_EULA="YES",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for k in ("XDG_CACHE_HOME","XDG_CONFIG_HOME","XDG_DATA_HOME","XDG_STATE_HOME","WARP_CACHE_PATH"):
        env[k]=f"/tmp/sharpstep-multimodal-{lane_id}/{k.lower()}"
    for clip in clips:
        dest=HERE/"physical"/clip["clip_id"]
        if dest.exists():
            verify(dest); continue
        temp=dest.parent/(dest.name+f".attempt-{time.time_ns()}")
        temp.mkdir(parents=True)
        with (temp/"runtime.log").open("w") as log:
            result=subprocess.run(["taskset","-c",cores,sys.executable,"-Bu",__file__,"one",clip["clip_id"],str(temp)],
                                  stdout=log,stderr=subprocess.STDOUT,env=env)
        if result.returncode:raise RuntimeError(f"{result.returncode} {temp}/runtime.log")
        verify(temp); temp.rename(dest)
        print(dest.name,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="one":
        try: collect(sys.argv[2],Path(sys.argv[3]))
        except BaseException:
            import traceback
            traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    else:
        entries=design()
        if sys.argv[1]=="run":
            lanes=3
            with ThreadPoolExecutor(lanes) as pool:list(pool.map(lane,[(i,entries[i::lanes]) for i in range(lanes)]))
