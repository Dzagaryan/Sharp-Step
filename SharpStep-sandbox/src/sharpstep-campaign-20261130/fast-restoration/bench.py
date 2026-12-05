from pathlib import Path
import argparse
import importlib.util
import json
import os
from time import perf_counter_ns,process_time_ns
import cv2
import numpy as np
import torch
from fast import HERE,sequence,FastRestore,photon
from processor import FastProcessor

from inputs import SRC,previous
s=importlib.util.spec_from_file_location("checked_batch_output",HERE.parent/"temporal-network/evaluate.py")
ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref)
ref.Restore=FastRestore;ref.HERE=HERE

def main(threads):
    torch.set_num_threads(threads);cv2.setNumThreads(1)
    cpus=sorted(os.sched_getaffinity(0))
    bank=ref.weights(841135,("rgb","video","motion","task"))
    details=[]
    for key,light,ms in (("0003",50,20),("0011",200,12),("0019",1000,8)):
        with np.load(SRC/"motion"/(key+".npz")) as z:
            clock,arr,gyro=previous.reference.sensors(z)
        with np.load(SRC/"images"/key/"38.npz") as z:
            raw=z[f"raw_{light}_{ms}"][-12:];centers=z["centers"][1:]
        source=sequence(raw,clock,arr,gyro,centers,light,ms)
        expected=ref.output(bank,source,light,ms)
        for mode in bank:
            start=perf_counter_ns()
            op=FastProcessor(mode);construction=(perf_counter_ns()-start)/1e6
            ticks=[];cpu=[];diff=[]
            for i,(r,t) in enumerate(zip(raw,centers)):
                elig=arr<=t+ms/2000+1e-10
                inputs=(r,light,ms,t,clock[elig],arr[elig],gyro[elig])
                w,c=perf_counter_ns(),process_time_ns()
                got=op.process(*inputs)
                ticks.append((perf_counter_ns()-w)/1e6);cpu.append((process_time_ns()-c)/1e6)
                diff.append(np.abs(got.astype("i2")-expected[mode][i]))
            d=np.stack(diff)
            if d.max()>1 or (d!=0).mean()>.001:
                raise ValueError((mode,int(d.max()),float((d!=0).mean())))
            details.append(dict(key=key,mode=mode,light=light,ms=ms,construct_ms=construction,
                wall_ms=ticks,cpu_ms=cpu,lsb_changed=int((d!=0).sum()),total=d.size,max_diff=int(d.max())))
    out=HERE/("bench-"+str(threads)+"-"+"_".join(map(str,cpus))+".json")
    out.write_text(json.dumps(dict(threads=threads,cpus=cpus,records=details),indent=1)+"\n")

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("threads",type=int)
    main(a.parse_args().threads)
