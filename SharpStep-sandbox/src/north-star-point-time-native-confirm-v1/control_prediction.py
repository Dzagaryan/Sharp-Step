"""Моторная координата из поступившего RGB, фактически доставленных IMU/команд."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'north-star-point-actor-time-gyro-dev-v1'))
from predict import project,F,CX,CY,offset

def clip(xy,p):
    xy=np.asarray(xy,float);v=np.asarray(p)-xy
    return (xy+v*min(1.,8/max(np.linalg.norm(v),1e-10))).tolist()
def command_only(xy,begin,end,commands,poll):
    # Separate capability: no sensor arguments or sensor timestamp grid.
    cmds=[v for v in commands if v[0]<=end+1e-12 and v[1]<poll]
    times=np.array([m[0] for m in cmds])
    tt=np.unique(np.r_[begin,times[(times>begin)&(times<end)],end]);move=np.zeros(3);rr=np.eye(3)
    for u,v in zip(tt[:-1],tt[1:]):
        j=int(np.searchsorted(times,u+1e-12,side='right'))-1
        if j<0:continue
        cmd=cmds[j][2];dt=v-u;move+=rr@np.r_[cmd[:2],0.]*dt
        rr=rr@Rotation.from_rotvec([0.,0.,cmd[2]*dt]).as_matrix()
    ray=np.array([1.,(CX-xy[0])/F,(CY-xy[1])/F]);n=rr.T@(2*ray+offset-move)-offset
    return clip(xy,[CX-F*n[1]/n[0],CY-F*n[2]/n[0]])
def measured(kind,xy,prev,begin,end,sensors,commands,poll):
    if kind not in ('GI','GCI'):raise ValueError(kind)
    obs=[v for v in sensors if v[0]<=end+1e-12 and v[1]<=poll]
    cmd=[v for v in commands if v[0]<=end+1e-12 and v[1]<poll] if kind=='GCI' else []
    t=np.array([v[0] for v in obs]);h=np.array([v[1] for v in obs]);w=np.array([v[2] for v in obs],float).reshape(-1,3)
    mt=np.array([v[0] for v in cmd]);mh=np.array([v[1] for v in cmd]);b=np.array([v[2] for v in cmd],float).reshape(-1,3)
    def advance(p,start,stop):return project(p,start,stop,t,h,w,mt,mh,b,poll,kind=='GCI')
    xy=np.asarray(xy,float);v=advance(xy,begin,end)
    if prev is not None:v+=(xy-advance(prev,begin-1/30,begin))*((end-begin)*30)
    return clip(xy,v)
