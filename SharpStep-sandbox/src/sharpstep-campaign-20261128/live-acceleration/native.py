"""Use exactly the base native entry, injecting only accelerated causal RGB for the new arm."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'live-prototype'
ROOT=HERE.parents[2]
sys.path[:0]=[str(PREV),str(HERE)]
import live

def factory(mode):
    if mode in ('C','Photon'):
        return live.install(mode)
    base=live.install('C')
    class Accelerated(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            from decoder import Fast
            self.fast=Fast();self.fast.load_selector()
            self.budget=json.loads((HERE/'selection.json').read_text())['budget']
            self.kind='Accelerated'

        def restored_image(self,job,gyro):
            from decoder import filter_rgb
            start=time.perf_counter_ns()
            i=job['index'];img=job['raw'];previous=self.prior;self.prior=img
            assert self.exposure_ms(i)==20 and img.shape==(216,384,3)
            change=self.delta(img,previous) if previous is not None else None
            active=change is not None and change>4
            pose=None;valid=None;count=0
            if active:
                pose=self.motion.predict(job['center'],job['cutoff'],'C_joint')
                valid=bool(self.motion.last_valid)
                out,count=self.fast.apply(img,previous,pose,self.budget)
            else:
                out=filter_rgb(img,1000,20)
            stop=time.perf_counter_ns()
            self.decodes.append(dict(frame_id=i,start_ns=start,stop_ns=stop,active=active,change=change,
                                  history_valid=valid,pose=None if pose is None else pose.tolist(),selected_tiles=count))
            return out

        def finish(self):
            super().finish()
            p=self.output/'integration.json'
            obj=json.loads(p.read_text());obj['mode']='Accelerated';obj['budget']=self.budget
            p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    return Accelerated

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=['C','Photon','Accelerated'])
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--design',type=Path,default=PREV/'design.json')
    p.add_argument('--clip',default='01');p.add_argument('--arm',default='fixed20-photon')
    p.add_argument('--assets',type=Path,default=ROOT/'assets/go2-rough')
    args=p.parse_args()
    try:
        with patch.object(live.photon_servo,'PhotonServo',factory(args.mode)):
            launcher=live.native_servo.run(args)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
