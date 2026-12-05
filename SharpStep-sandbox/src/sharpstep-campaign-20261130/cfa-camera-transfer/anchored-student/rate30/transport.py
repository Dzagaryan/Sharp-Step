from pathlib import Path
import os
import sys
import tarfile
import tempfile
import time
import numpy as np
import torch
from stress import HERE,clocks

def pin(cores):
    for p in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(p.name),set(cores))
        except ProcessLookupError:pass

def main():
    while len(list((HERE/'motor').glob('*/*.json')))<144:time.sleep(1)
    out=HERE/'transfer';out.mkdir(exist_ok=True)
    sources=['grand-holdout','native-0003','grand-train','native-0002']
    quotas=[('1P',[10]),('2P',[8,10])]
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(HERE.parent/'camera-residual-cpu.tar.gz') as ar:ar.extractall(td,filter='data')
        sys.path.insert(0,td)
        from camera_residual import CameraResidual,configure_cpu
        from camera_residual.operator import parent
        for j,s in enumerate(sources):
            p=HERE/'arrays'/(s+'.npz')
            with np.load(p) as a:fold=str(a['profile'])
            for h in range(2):
                quota,cores=quotas[(j+h)%2];pin(cores);configure_cpu(len(cores));pin(cores)
                for k in range(3):
                    tag=('parent','original','optimized')[(j+h+k)%3]
                    for z in range(2):
                        transfer=('pipe','shared')[(j+h+k+z)%2]
                        dest=out/f'{s}-{quota}-{tag}-{transfer}.json'
                        if dest.is_file():continue
                        op=parent(fold) if tag=='parent' else CameraResidual(fold,'frozen' if tag=='original' else 'optimized')
                        clocks(p,tag,op,dest,transfer);print(s,quota,tag,transfer,flush=True)
if __name__=='__main__':main()
