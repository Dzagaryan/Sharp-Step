"""Shared observable Photon and the registered dark-only one-frame luminance correction."""
import ctypes
import importlib.util
import sys
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;PROJECT=RUNS.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
observe=load('frozen_light_observer',RUNS/'north-star-observed-light-pre-v1/light_policy.py').observe
exact=load('frozen_exact_photon',RUNS/'north-star-readout-bench-v1/optimized.py').filter_rgb_exact
sys.path[:0]=[str(PROJECT/'control_gs'),str(PROJECT/'restoration'),str(PROJECT)]
import temporal_photon_gs as legacy
import temporal_causal_gs as causal
from servo_motion import ServoMotion
from photon_restore import filter_rgb
lib=ctypes.CDLL(str(HERE/'light_temporal.so')).blend
lib.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int];lib.restype=None
YY,XX=np.indices((216,384),dtype='f4')
def current(raw):
    budget=float(np.exp(observe(raw,8)[0]));return exact(raw,budget,8),budget

class Fast:
    def __init__(self):
        self.dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.history=None
    def __call__(self,raw):
        photon,e=current(raw);gray=cv2.cvtColor(photon,cv2.COLOR_RGB2GRAY)
        raw_y=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY);small=cv2.resize(gray,(96,54),interpolation=cv2.INTER_AREA)
        smoothed=cv2.blur(gray,(3,3))
        history=self.history;self.history=(small,cv2.merge((raw_y,smoothed)))
        if history is None or e>=500:return photon
        old_small,planes=history
        flow=cv2.resize(self.dis.calc(small,old_small,None),(384,216))*4
        x=XX+flow[:,:,0];y=YY+flow[:,:,1]
        mask=((x>=0)&(x<=383)&(y>=0)&(y<=215)).astype('u1')
        warped=cv2.remap(planes,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        out=np.empty_like(raw)
        lib(*(z.ctypes.data for z in (photon,raw_y,gray,smoothed,warped,mask,out)),gray.size)
        return out

class Delivered(causal.TemporalPoseTrack):
    def __init__(self,case,mode,centers):
        super().__init__();self.centers=centers;self.mode=mode
        with np.load(case/'physics/trajectory.npz') as z:
            self.t=z['time_s'];self.imu=z['imu'][0];self.joints=z['joints'][0];self.feet=z['contacts_n'][0]
        with np.load(case/'actual-actions.npz') as a:
            self.stamp=a['applied_s'];self.body=a['command_body_3'];self.targets=a['processed_joint_targets_12']
        self.h=0;self.j=0;self.motion=ServoMotion()
    def push_at(self,i):
        c=self.centers[i];close=c+.004
        while self.h<len(self.t) and self.t[self.h]<=close:
            h=self.h
            self.motion.telemetry(float(self.t[h]),self.imu[h,:3],self.imu[h,3:],self.joints[h,:12],self.joints[h,12:],self.feet[h]);self.h+=1
        if self.mode=='C':
            while self.j<len(self.stamp) and self.stamp[self.j]<=close:
                j=self.j;self.motion.issued(float(self.stamp[j]),self.body[j],self.targets[j]);self.j+=1
        pose=causal.predict_nominal(self.motion,close,self.mode);self.push(i,c,pose)
