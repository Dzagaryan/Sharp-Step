"""Interleaved single-image timing through the complete delivered-packets-to-RGB entry point."""
import argparse
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from study_data import HERE,ARMS,write_rows,save_json
from data import read
from development_inputs import roles
from prospective import FrameArray
from restore import RobotRestorer
from screen import SEEDS,configure
from selection import digest

def status():
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.used,utilization.gpu","--format=csv,noheader"]).decode().strip()
    clients=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).decode().splitlines()
    return dict(gpu=gpu,compute_processes=len(clients))

def run(stage):
    configure();root=HERE if stage==1 else HERE/f"round{stage}"
    lock=root/"freeze.json"
    chosen=read(lock);seed=SEEDS[0];rng=np.random.default_rng(126206)
    label=chosen["selected"]
    names=[(chosen["baseline_rgb"],"rgb")]
    if chosen.get("within_budget_rgb"):names.append((chosen["within_budget_rgb"],"rgb"))
    for model in dict.fromkeys((label["full"],label["balanced"])):
        names.extend((model,arm) for arm in [*ARMS,"full_command_path"])
    for model in chosen.get("additional_all_arms",[]):names.extend((model,arm) for arm in ARMS)
    if chosen.get("previous_winner"):names.append((chosen["previous_winner"],"full"))
    names=list(dict.fromkeys(names))
    models={}
    for m,arm in names:
        key="archive__"+m.removeprefix("archived-") if m.startswith("archived-") else m
        models[m,arm]=RobotRestorer(key,"full" if arm=="full_command_path" else arm,seed,arm=="full_command_path")
    info=HERE/"maneuvers";dev=roles()["development_validation"];routes=read(info/"routes.json")
    cases=[]
    for f in dev:
        row=sorted((r for r in routes if r["family"]==f),key=lambda r:r["key"])[0]
        d=info/"dataset"/row["key"];motion=Path(row["motion"])
        with np.load(info/"coldstart"/(row["key"]+".npz")) as z:frames=FrameArray(z["x"],np.load(d/"raw.npy",mmap_mode="r"))
        buffers={k:model.open(motion,motion.parents[1]/"wire.json") for k,model in models.items()}
        for frame in (0,7,8,35,74,112,149):
            cases.append((f,row["key"],frame,np.asarray(frames[frame]).copy(),buffers))
    rng.shuffle(cases);before=status()
    for k in names:
        for _,_,j,rgb,buffers in cases[:6]:models[k](rgb,buffers[k],(j+.5)/30)
    results=[];summaries=[]
    for fam,route,j,rgb,buffers in cases:
        for index in rng.permutation(len(names)):
            k=names[index]
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            image=models[k](rgb,buffers[k],(j+.5)/30)
            end=time.perf_counter_ns()
            if image.shape!=rgb.shape or image.dtype!=np.uint8:raise ValueError((k,route,j))
            results.append(dict(arch=k[0],arm=k[1],family=fam,route=route,frame=j,ms=(end-start)/1e6))
    for k in names:
        times=[r["ms"] for r in results if (r["arch"],r["arm"])==k]
        summaries.append(dict(arch=k[0],arm=k[1],calls=len(times),median_ms=np.median(times),p95_ms=np.quantile(times,.95)))
    dst=HERE/"latency"/f"series-{stage}"
    write_rows(dst/"samples.csv",results);write_rows(dst/"summary.csv",summaries)
    save_json(dst/"environment.json",dict(before=before,after=status(),torch=str(torch.__version__),seed=seed,
             families=dev,lock_sha256=digest(lock),protocol_sha256=digest(HERE/"latency/protocol.txt")))
    print(summaries,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("series",type=int,choices=(1,2,3));run(p.parse_args().series)
