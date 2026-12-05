"""Online decision features. Sensorless and commandless heads have no endpoint for that bus."""
from collections import deque
import time
import numpy as np

class CommandPort:
    def __init__(self):self.recent=deque(maxlen=6);self.count=0
    def push(self,t,host,body,joint):
        self.recent.append((t,host,np.r_[body[2],joint].astype(float)));self.count+=1
    def read(self,t,host):
        prev=[r for r in self.recent if r[0]<t-1e-8 and r[1]<=host][-5:]
        if len(prev)<5:return None,None
        data=[v for _,_,v in prev];return np.r_[data[-1],np.mean(data,axis=0)],dict(sim=[q[0] for q in prev],host=prev[-1][1])

class SensorPort:
    def __init__(self):self.ports=[deque(maxlen=8) for i in range(3)];self.count=0
    def push(self,t,g,a,q,dq,force):
        self.count+=1;host=time.monotonic();k=round(t*200)
        if k%20==0:self.ports[0].append((t,t+.020,host,np.r_[g,a].astype(float)))
        if k%4==0:self.ports[1].append((t,t+.020,host,np.r_[q,dq].astype(float)))
        if k%2==0:self.ports[2].append((t,t+.005,host,np.ravel(force).astype(float)))
    def read(self,t,host):
        selected=[next((r for r in reversed(p) if r[1]<=t+1e-10 and r[2]<=host),None) for p in self.ports]
        if any(r is None for r in selected) or t<.1-1e-9:return None,None
        imu,q,f=(r[-1] for r in selected)
        v=np.r_[imu,q[:12].reshape(3,4).mean(1),q[12:].reshape(3,4).mean(1),f/100]
        return v,dict(measured=[r[0] for r in selected],release=[r[1] for r in selected],host=[r[2] for r in selected])

class Ingress:
    def __init__(self,arm):
        self.sensors=SensorPort() if arm in ('RS','RSJ') else None
        self.commands=CommandPort() if arm in ('RJ','RSJ') else None
        self.rgb=deque(maxlen=3);self.log={}
    def features(self,t,m):
        h=time.monotonic();k=round(50*t);r=dict(t=t,entered=h,sensor=None,command=None);self.log[k]=r
        if m is not None:self.rgb.append((t,m))
        if m is None or len(self.rgb)<3:r['exit']=time.monotonic();return None
        t0,(u0,v0,_)=self.rgb[0];u,v,area=m;f=220.8
        arrays=[[(u-191.5)/f,(v-107.5)/f,np.log(area)/6,(u-u0)/(f*(t-t0)),(v-v0)/(f*(t-t0))]]
        for port,name in [(self.sensors,'sensor'),(self.commands,'command')]:
            if port is not None:
                val,r[name]=port.read(t,h)
                if val is None:r['exit']=time.monotonic();return None
                arrays.append(val)
        result=np.concatenate(arrays);r['exit']=time.monotonic();return result,None
