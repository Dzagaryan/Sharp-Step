import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch
import numpy as np
import native
from live import filter_rgb

def warm_type(mode):
    class Prepared(native.factory(mode)):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            rng=np.random.default_rng(119829)
            raw=rng.integers(12,240,(216,384,3),dtype=np.uint8)
            prior=np.roll(raw,1,axis=1)
            pose=(np.linspace(-.01,.01,5)[:,None]*[[.03,.02,0.,.5,-.7,1.2]]).astype('f4')
            row=[]
            for _ in range(3):
                start=time.perf_counter_ns()
                if mode=='Accelerated':
                    out,tiles=self.fast.apply(raw,prior,pose,self.budget)
                elif mode=='C':
                    out=self.cal.apply(self.model.net,self.model.reg,raw,pose,True);tiles=84
                else:
                    out=filter_rgb(raw,1000,20);tiles=0
                elapsed=(time.perf_counter_ns()-start)/1e6
                assert out.shape==raw.shape and out.dtype==np.uint8
                row.append(dict(ms=elapsed,tiles=tiles))
            (self.output/'warm.json').write_text(json.dumps(row,indent=2)+'\n')
    return Prepared

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['C','Photon','Accelerated'])
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--design',type=Path,default=native.PREV/'design.json')
    p.add_argument('--clip',default='01');p.add_argument('--arm',default='fixed20-photon')
    p.add_argument('--assets',type=Path,default=native.ROOT/'assets/go2-rough')
    args=p.parse_args()
    try:
        with patch.object(native.live.photon_servo,'PhotonServo',warm_type(args.mode)):
            launcher=native.live.native_servo.run(args)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
