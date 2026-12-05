from pathlib import Path
import argparse
import importlib.util
import json
from time import perf_counter_ns
import cv2
import numpy as np
import torch
from inputs import HERE,SRC,previous,sequence
from stream import StreamingRestorer

s=importlib.util.spec_from_file_location("sharpstep_neural_evaluation",HERE/"evaluate.py")
evaluation=importlib.util.module_from_spec(s)
s.loader.exec_module(evaluation)

def main(threads):
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    details=[]
    for key,light,ms in (("0003",50,20),("0011",200,12),("0019",1000,8)):
        with np.load(SRC/"motion"/(key+".npz")) as z:
            clock,arr,gyro=previous.reference.sensors(z)
        with np.load(SRC/"images"/key/"38.npz") as z:
            raw=z[f"raw_{light}_{ms}"][-12:];centers=z["centers"][1:]
        modes=("rgb","video","motion","task")
        buf=sequence(raw,clock,arr,gyro,centers,light,ms)
        batch=evaluation.output(evaluation.weights(841135,modes),buf,light,ms)
        for m in modes:
            op=StreamingRestorer(m)
            d=[];times=[]
            for i,(img,t) in enumerate(zip(raw,centers)):
                eligible=arr<=t+ms/2000+1e-10
                then=perf_counter_ns()
                actual=op.process(img,light,ms,t,clock[eligible],arr[eligible],gyro[eligible])
                times.append((perf_counter_ns()-then)/1e6)
                d.append(np.abs(actual.astype("i2")-batch[m][i]).astype("u1"))
            diff=np.stack(d)
            # Batch shape 1 vs 4 can differ by a single RGB8 LSB at rounding boundaries.
            if diff.max()>1 or (diff!=0).mean()>.0005:
                raise ValueError((key,m,int(diff.max()),float((diff!=0).mean())))
            details.append(dict(key=key,light=light,ms=ms,mode=m,pixels=diff.size,
                max_rgb=int(diff.max()),different_rgb=int((diff!=0).sum()),host_ms=times))
    (HERE/f"stream-{threads}threads.json").write_text(json.dumps(details,indent=1)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--threads",type=int,default=2)
    main(p.parse_args().threads)
