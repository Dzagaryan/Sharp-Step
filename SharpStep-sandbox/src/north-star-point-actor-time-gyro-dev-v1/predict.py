"""Только измерения с обеими causal отсечками. Угловая скорость корпуса в FLU."""
import numpy as np
from scipy.spatial.transform import Rotation
F=220.8;CX=191.5;CY=107.5;offset=np.array([.15,0.,.15])
def project(xy,begin,end,t,host,gyro,motor_t,motor_host,body,poll,with_command):
    use=(t<=end+1e-12)&(host<=poll)
    all_t=t[use];gg=gyro[use]
    tt=np.unique(np.r_[begin,all_t[(all_t>begin)&(all_t<end)],end])
    q=np.eye(3);move=np.zeros(3)
    valid_cmd=(motor_t<=end+1e-12)&(motor_host<poll)
    mt=motor_t[valid_cmd];body=body[valid_cmd]
    for u,v in zip(tt[:-1],tt[1:]):
        j=int(np.searchsorted(all_t,u+1e-12,side='right'))-1
        rate=np.zeros(3) if j<0 else gg[j]
        if with_command:
            k=int(np.searchsorted(mt,u+1e-12,side='right'))-1
            if k>=0:move+=q@np.r_[body[k,:2],0.]*(v-u)
        q=q@Rotation.from_rotvec(rate*(v-u)).as_matrix()
    ray=np.array([1.,(CX-xy[0])/F,(CY-xy[1])/F])
    final=q.T@ray if not with_command else q.T@(2*ray+offset-move)-offset
    return np.array([CX-F*final[1]/final[0],CY-F*final[2]/final[0]])
def predictions(xy,prev,begin,end,raw):
    xy=np.array(xy);t,host,gyro,mt,mh,body,poll=raw
    def advance(p,b,e,command):return project(p,b,e,t,host,gyro,mt,mh,body,poll,command)
    g=advance(xy,begin,end,False);c=advance(xy,begin,end,True)
    iv=xy;gi=g;ci=c
    if prev is not None:
        p=np.array(prev);dt=1/30;scale=(end-begin)/dt
        iv=xy+(xy-p)*scale
        gi=g+(xy-advance(p,begin-dt,begin,False))*scale
        ci=c+(xy-advance(p,begin-dt,begin,True))*scale
    out={}
    for key,v in [('H',xy),('I',iv),('G',g),('GI',gi),('GC',c),('GCI',ci)]:
        d=v-xy;out[key]=(xy+d*min(1.,8/max(np.linalg.norm(d),1e-10))).tolist()
    return out
