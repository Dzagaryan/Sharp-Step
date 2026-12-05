"""Offline identified input / virtual two-axis mount. No hardware connection."""
import os,sys,json
from pathlib import Path
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent;RUNS=HERE.parents[1];PRIOR=RUNS/'sharpstep-campaign-20261128/fast-imu'
sys.path.insert(0,str(PRIOR))
import motion
DEV=motion.TEST;HOLD=HERE.parent/'command-to-landmark/independent'
BASES=('gyro','trend','sensor','half')
PLANT=dict(hz=12.,delay=10,vmax=180.,amax=4000.,pan=30.,tilt=20.,backlash=0.,lever=0.)
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,allow_nan=False,separators=(',',':'))+'\n');tmp.replace(p)

def angular_rate(path):
    r0=Rotation.from_rotvec(path[:,0,3:]);r1=Rotation.from_rotvec(path[:,-1,3:])
    return (r0.inv()*r1).as_rotvec()/.02

def controls(d,pkt,siblings):
    idx=np.arange(60,len(d['time_s'])-4);cut=d['time_s'][idx];centers=cut+.020
    ready=motion.features(d,centers,cut,'fast')
    base,response,gain=motion.load_heads()['fast','pre'];pred=motion.sensor(ready,base,gain)
    sensor=angular_rate(pred);gyro=d['imu'][idx,:3].astype(float)
    baselines=dict(gyro=gyro,trend=gyro+(gyro-d['imu'][idx-4,:3]).clip(-3,3),sensor=sensor,half=(sensor+gyro)/2)
    # Only content and observed receipt at/before each cutoff can change a control signal.
    pkts={'correct':pkt,'late':dict(pkt,sim_s=10.)}
    for i,sp in enumerate(siblings):pkts['wrong'+str(i+1)]=dict(pkt,packet=sp['packet'])
    diff={}
    for key,req in pkts.items():
        xf=motion.plan_features(centers,cut,ready[2],req)
        dv=motion.evaluate_head(xf,response);learned=angular_rate(pred+dv)-sensor
        cp=req['packet'];active=(cut+1e-12>=req['sim_s'])&(centers+1e-12>=cp['apply_sim_s'])&(centers<cp['end_sim_s']-1e-12)
        plain=np.zeros_like(gyro);plain[:,2]=active*(cp['yaw_rad_s']-gyro[:,2])
        # Without early delivery, an ordinary present-intent interface may act only after the actual command takes effect.
        now=np.zeros_like(gyro);mask=(cut+1e-12>=max(req['sim_s'],cp['apply_sim_s']))&(cut<cp['end_sim_s'])
        now[:,2]=mask*(cp['yaw_rad_s']-gyro[:,2])
        diff[key]=dict(learned=learned,plain=plain,now=now)
        assert np.max(np.abs(learned[cut<req['sim_s']-1e-12]),initial=0)<1e-10
    return cut,baselines,diff

@njit(cache=True)
def actuator(w,dt,bandwidth,lag,speed,acc,stops,backlash):
    n=len(w)*5;angle=np.zeros((n,2));v=np.zeros(2);shaft=np.zeros(2);state=np.zeros(2)
    request=np.zeros((n,2));stat=np.zeros((n,4));last=np.zeros(2)
    alpha=1.-np.exp(-2.*np.pi*bandwidth*dt)
    for k in range(n-1):
        angle[k]=state
        if k%5==0:
            s=k//5;p=state[0];q=state[1];cp=np.cos(p);sp=np.sin(p);cq=np.cos(q);sq=np.sin(q)
            dot=w[s,0]*cq*cp+w[s,1]*cq*sp-w[s,2]*sq
            last[0]=-(w[s,2]+sq*dot)/(cq*cq)-p/.30
            last[1]=sp*w[s,0]-cp*w[s,1]-q/.30
        request[k]=last
        for ax in range(2):
            u=request[k-lag,ax] if k>=lag else 0
            if abs(u)>speed:stat[k,0]=1
            aim=min(speed,max(-speed,u));dv=(aim-v[ax])*alpha
            if abs(dv)>acc*dt:stat[k,1]=1
            nv=v[ax]+min(acc*dt,max(-acc*dt,dv));nq=shaft[ax]+(nv+v[ax])*.5*dt
            if abs(nq)>stops[ax]:
                nq=min(stops[ax],max(-stops[ax],nq));nv=0.;stat[k,2]=1
            v[ax]=nv;shaft[ax]=nq
            physical=min(nq+backlash*.5,max(nq-backlash*.5,state[ax]))
            stat[k,3]+=abs(physical-state[ax]);state[ax]=physical
    angle[-1]=state
    return angle,stat

class Case:
    def __init__(self,src,spec,peers):
        self.spec=spec;folder=src/'physical'/spec['clip_id'];self.pkt=motion.packet(folder)
        assert self.pkt['packet']==spec['packet']
        sib=[motion.packet(src/'physical'/o['clip_id']) for o in peers if o['clip_id']!=spec['clip_id']]
        self.data=d=motion.load_streams(folder/'physics/trajectory.npz',0);self.cut,self.bases,self.diff=controls(d,self.pkt,sib)
        self.t=self.cut[0]+np.arange(len(self.cut)*5)*.001;self.g=Slerp(d['time_s'],Rotation.from_quat(d['camera_orientation_wxyz'][:,[1,2,3,0]]))
        frames=read(folder/'frames.json')['frames'];apply=self.pkt['packet']['apply_sim_s']
        ix=next(i for i,f in enumerate(frames) if f['center_s']+1e-12>=apply)
        self.centers=np.array([f['center_s'] for f in frames[ix:ix+4]])
        self.audit=dict(receipt=self.pkt['sim_s'],apply=apply,first=ix,centers=self.centers.tolist())
    def native(self,t):
        shape=t.shape;tt=t.ravel()
        p=np.stack([np.interp(tt,self.data['time_s'],col) for col in self.data['camera_position_m'].T],axis=-1)
        return p.reshape(*shape,3),self.g(tt).as_matrix().reshape(*shape,3,3)
    def run(self,base,ff,gain,receipt,plant):
        w=self.bases[base]
        if ff:w=w+gain*self.diff[receipt][ff]
        lim=np.deg2rad([plant['pan'],plant['tilt']])
        return actuator(w,.001,plant['hz'],int(plant['delay']),np.deg2rad(plant['vmax']),np.deg2rad(plant['amax']),lim,np.deg2rad(plant['backlash']))

def mount_matrix(t,grid,angles):
    va=np.stack([np.interp(t.ravel(),grid,x) for x in angles.T],axis=1)
    return Rotation.from_euler('ZY',va).as_matrix().reshape(*t.shape,3,3)
