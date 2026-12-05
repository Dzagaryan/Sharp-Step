"""Та же широкая камера, четыре заранее заданные ограниченные двигательные дозы."""
import importlib.util
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parent
WIDE=ROOT.parent/'north-star-moving-target-wide-dev-v1'
spec=importlib.util.spec_from_file_location('calibrated_wide_session',WIDE/'native.py')
opt=importlib.util.module_from_spec(spec);spec.loader.exec_module(opt)
engine=opt.base
engine.ROOT=ROOT
std=engine.Camera.steer
starts={'moving-02':56,'moving-04':63}

def steer(self,t,default):
    yaw=std(self,t,default)
    k=round(t*50);start=starts[self.route['clip_id']]
    override=start<=k<start+15
    self.pending[k]['observed_yaw']=yaw
    if override:
        yaw=-.7 if self.arm=='minus' else .7
        self.pending[k]['yaw']=yaw
    self.pending[k]['override']=override
    return yaw

engine.Camera.steer=steer
if __name__=='__main__':
    try:engine.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
