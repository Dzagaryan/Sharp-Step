"""Один детектор и один закон управления, различается доступная история."""
from collections import deque
import cv2
import numpy as np

F=220.8

def marker(rgb):
    r,g,b=cv2.split(rgb)
    mask=(r>=90)&(cv2.subtract(r,g)>=36)&(cv2.subtract(g,b)>=25)
    mask=cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((5,5),'u1'))
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if n<=1:return None
    k=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));area=int(stats[k,cv2.CC_STAT_AREA])
    if area<80:return None
    return (float(centers[k,0]),float(centers[k,1]),area)


class History:
    def __init__(self,commands=True):
        self.commands=commands
        self.imu=[];self.joint=[];self.contact=[];self.motors=[]
        self.detect=deque(maxlen=3)
    def telemetry(self,t,g,a,q,dq,force):
        k=round(t*200)
        if k%20==0:self.imu.append((t+.020,np.r_[g,a].astype(float)))
        if k%4==0:self.joint.append((t+.020,np.r_[q,dq].astype(float)))
        if k%2==0:self.contact.append((t+.005,np.ravel(force).astype(float)))
    def issued(self,t,body,targets):
        if self.commands:self.motors.append((t,np.r_[body[2],np.ravel(targets)].astype(float)))
    def features(self,t,marker):
        if marker is None:return None
        self.detect.append((t,marker))
        if len(self.detect)<3:return None
        latest=lambda a:next((v for tt,v in reversed(a) if tt<=t+1e-10),None)
        imu,joint,force=[latest(a) for a in (self.imu,self.joint,self.contact)]
        prev=[v for tt,v in self.motors if tt<t-1e-8][-5:]
        if any(v is None for v in (imu,joint,force)) or t<.1-1.e-9 or (self.commands and len(prev)<5):return None
        t0,(x0,y0,_)=self.detect[0];x,y,area=marker
        xy=[(x-191.5)/F,(y-107.5)/F,np.log(area)/6,(x-x0)/(F*(t-t0)),(y-y0)/(F*(t-t0))]
        sensed=np.r_[xy,imu,joint[:12].reshape(3,4).mean(1),joint[12:].reshape(3,4).mean(1),force/100.]
        if not self.commands:return sensed,None
        commands=np.r_[prev[-1],np.mean(prev,axis=0)]
        return sensed,np.r_[sensed,commands]


def probability(data,vector):
    x=np.clip((vector-data['mean'])/data['scale'],-5,5)
    z=float(x@data['weights']+data['bias'])
    return 1/(1+np.exp(-np.clip(z,-50,50)))
