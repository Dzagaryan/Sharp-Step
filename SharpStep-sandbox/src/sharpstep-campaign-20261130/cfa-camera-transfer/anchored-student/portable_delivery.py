"""Receive complete RGB from the extracted optimized package on one P core at real 10 Hz."""
from pathlib import Path
import importlib
import json
import os
import sys
import tarfile
import tempfile
import numpy as np
from core import HERE,Stream
from assess import model
from confirmation import DESIGN,LEVELS
sys.path.insert(0,str(HERE/'execution'))
from run import ipc,connect,pin
from execution.report import summary

def main():
    delivered={};ipc.connect=connect;pin([10])
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(HERE/'camera-residual-cpu.tar.gz') as arc:
            arc.extractall(td,filter='data')
        sys.path.insert(0,td)
        api=importlib.import_module('camera_residual');api.configure_cpu(1)
        for fold,other in [('train','holdout'),('holdout','train')]:
            m=sorted(DESIGN['folds'][other])[0]
            net=model(fold,3200,'history')
            for start in [135,600]:
                path=HERE/'fresh/raw'/m/f'{start}.npz'
                with np.load(path) as a:
                    for l,ms in LEVELS:
                        reference=Stream(fold,net)
                        expected=np.stack([reference.process(code,t,l,ms) for code,t in zip(a[f'raw_{l}'],a['centers'])])
                        buyer=api.CameraResidual(fold,'optimized')
                        events=ipc.cycle(path,l,ms,buyer,expected)
                        if max(v['max_lsb'] for v in events)>1 or buyer.stream.calls:
                            raise ValueError('Extracted numerical mismatch or unbounded timing state')
                        delivered[f'{m}-{start}-{l}']=events
                print(fold,start,flush=True)
    stats=summary([r for rows in delivered.values() for r in rows])
    assert stats['frames']==144
    (HERE/'portable-delivery.json').write_text(json.dumps(dict(profile='optimized',cpu=sorted(os.sched_getaffinity(0)),
        source_cpu=18,receiver_cpu=23,stats=stats,records=delivered),indent=1)+'\n')
if __name__=='__main__':main()
