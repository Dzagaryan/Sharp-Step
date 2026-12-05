"""Warm single-frame latency without overlapping scoring or training, on all 14 pipelines."""
import gc
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from data import HERE,read,dump
from clearance import pixels
from pipeline import Pipeline,Recording
from trajectory import load
from analyze import write,OUT

def profile():
    selection=read(HERE/"selection.json")
    rows=[r for r in read(HERE/"routes.json") if r["split"]=="test"]
    out=[]
    for label,key in selection["main"].items():
        model=Pipeline(key);times=[];mem=0
        for r in [rows[i] for i in (0,1,6,7,12,13)]:
            x=np.load(pixels(r)/"raw.npy",mmap_mode="r");motion=Path(r["motion"])
            rec=Recording(motion,motion.parents[1]/"wire.json",model.arm==4) if model.arm>=2 else None
            for j in [1,1,4,8,12,17,22]:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                model.restore(x[j],rec,(r["ids"][j]+.5)/30)
                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                if j!=1:times.append(elapsed)
                mem=max(mem,torch.cuda.max_memory_allocated()/2**20)
        counts=0;predictor=""
        if model.trajectory:
            predictor="C" if model.arm==4 else "S";_,net=load(predictor,-1);counts=sum(p.numel() for p in net.parameters())
        out.append(dict(method=label,model=key,predictor=predictor,predictor_params=counts,
                        pipeline_params=selection["candidates"][key]["parameters"]+counts,
                        p50_ms=np.median(times),p95_ms=np.percentile(times,95),max_mib=mem,frames=len(times)))
        del model;gc.collect();torch.cuda.empty_cache()
    OUT.mkdir(exist_ok=True);write("profile.csv",out)
    dump(HERE/"environment.json",dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
        timing="one GPU, batch=1, warm, 30 raw full frames, playback signals already in RAM, includes causal features, predictor, GPU transfers, restoration and conversion to CPU RGB8; excludes opening archive, weight loading and PNG encoding"))
if __name__=="__main__":
    torch.set_num_threads(2);profile()
