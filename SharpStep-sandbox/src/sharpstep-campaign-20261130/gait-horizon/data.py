"""Causal inertial and leg features plus separate post-hoc target arrays on recorded motion."""
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
OLD=ROOT/'runs/sharpstep-campaign-20261128'
sys.path[:0]=[str(ROOT),str(ROOT/'cache/grandtour-cadence/python')]
from grandtour_read import FEET,zarr_array
from grandtour_exposure import angular_targets
SPLIT=json.loads((OLD/'physical-forecast-missions/frozen.json').read_text())
FREQ=np.arange(.75,5.01,.25)
TAU=np.arange(-99,1)/50.
BAND=np.exp(-2j*np.pi*FREQ[:,None]*TAU)
MODES=('imu','amplitude','phase')
def write(p,v):
    Path(p).write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
def held(t,v,grid,age):
    ii=np.searchsorted(t,grid,'right')-1
    ok=(ii>=0)&(grid-t[np.maximum(ii,0)]<=age+1e-7)
    return v[np.maximum(ii,0)],ok
def spectrum(a):
    # Samples end at cutoff. Every selected frequency and normalization uses past values only.
    mu=a.mean(1);d=a-mu[:,None];std=np.sqrt(np.mean(d*d,axis=1))
    norm=d/np.maximum(std[:,None],1e-4)
    ff=np.einsum('ft,ntc->nfc',BAND,norm,optimize=True)/len(TAU)
    power=np.abs(ff)**2; idx=np.argmax(power.mean(2),axis=1)
    freq=FREQ[idx]; row=np.arange(len(a)); chosen=ff[row,idx]
    ph=[chosen]
    for n in (2,3):
        kernel=np.exp(-2j*np.pi*n*freq[:,None]*TAU)
        ph.append(np.einsum('nt,ntc->nc',kernel,norm,optimize=True)/len(TAU))
    z=np.stack(ph,axis=1)
    def flatten(x):return x.reshape(len(a),-1)
    amp=np.c_[mu,std,flatten(np.abs(z)),freq,power.mean(2)]
    real=flatten(z.real);imag=flatten(z.imag)
    df=np.maximum(1,np.rint(50/freq).astype(int))
    rep=np.empty(len(a))
    for lag in np.unique(df):
        sel=df==lag
        x=norm[sel,:-lag];y=norm[sel,lag:]
        rep[sel]=np.sum(x*y,axis=(1,2))/np.sqrt(np.maximum(1e-10,np.sum(x*x,axis=(1,2))*np.sum(y*y,axis=(1,2))))
    return amp,real,imag,np.c_[freq,rep,power[row,idx].mean(1)]
def features(ti,im,tb,body,tl,legs,tc,cmd,cut,age):
    imuch=[];lg1=[];lg2=[];lg3=[];info=[];valid=[]
    for start in range(0,len(cut),128):
        t=cut[start:start+128];g=t[:,None]+TAU
        gi,ok=held(ti,im,g,age[0]);bo,ok2=held(tb,body,g,age[1])
        le,ok3=held(tl,legs,g,age[2]);raw,ok4=held(ti,im,t[:,None]-np.array([0,.005,.010,.020,.040,.080]),age[0])
        joy,jok=held(tc,cmd,t,.2); sensors=np.concatenate([gi,bo],2)
        x,xx,xy,ic=spectrum(sensors);l,lx,ly,lc=spectrum(le)
        imu=np.column_stack([raw.reshape(len(t),-1),sensors[:,[-1,-3,-5,-10]].reshape(len(t),-1),x,xx,xy,joy*jok[:,None],jok,ic])
        imuch.append(imu);lg1.append(l);lg2.append(lx);lg3.append(ly);info.append(np.column_stack([ic,lc]))
        valid.append(ok.all(1)&ok2.all(1)&ok3.all(1)&ok4.all(1))
    return [np.concatenate(v).astype('f4') for v in [imuch,lg1,lg2,lg3,info]],np.concatenate(valid)
def channel(folder,name,fields):
    with tarfile.open(folder/(name+'.tar')) as arc:return [zarr_array(arc,name+'/'+f) for f in fields]
def make_gt(mission):
    folder=ROOT/'cache/grandtour-exposure'/mission
    camera=channel(folder,'hdr_front',['timestamp'])[0];anchor=camera[0]
    ti,imu=channel(folder,'stim320_imu',['timestamp','ang_vel'])
    tb,body,acc=channel(folder,'anymal_imu',['timestamp','ang_vel','lin_acc'])
    tc,cmd,ang=channel(folder,'anymal_command_twist',['timestamp','linear','angular'])
    aa=channel(folder,'anymal_state_state_estimator',['timestamp','joint_positions','joint_velocities']+[f+'_state' for f in FEET]+[f+'_wrench_force' for f in FEET])
    tl,q,dq=aa[:3];state=np.column_stack([a.reshape(-1) for a in aa[3:7]]);assert np.isin(state,[0,1,2]).all()
    force=np.column_stack([np.linalg.norm(a,axis=1) for a in aa[7:11]])
    legs=np.column_stack([q,dq,force,state==1,state==2])
    ti,tb,tl,tc=[x-anchor for x in (ti,tb,tl,tc)]
    c=np.arange(3.,min(camera[-1]-anchor,ti[-1])-.04,.100)
    c=c[:len(c)//6*6].reshape(-1,6)
    cut=c-.0355;points=c[:,:,None]+np.arange(-20,21,10)*.001
    v,good=features(ti,imu,tb,np.c_[body,acc],tl,legs,tc,np.c_[cmd[:,:2],ang[:,2]],cut.ravel(),[.006,.011,.021])
    reference=angular_targets(points.ravel()-.0055,ti,imu,.006)[0].reshape(points.shape)
    cycles=[]
    for j in range(4):
        a=np.flatnonzero((state[:-1,j]==0)&(state[1:,j]==1)&(np.diff(tl)<.021))+1
        cycles.extend(np.diff(tl[a]).tolist())
    return pack(c,cut,points,reference,v,good,np.array(cycles))
def pack(c,cut,points,ref,v,good,cycles):
    use=good.reshape(c.shape).all(1)&np.isfinite(ref).all(axis=(1,2))
    y={k:a.reshape(*c.shape,-1)[use] for k,a in zip(['imu','amplitude','real','imag','period'],v)}
    return dict(center=c[use],cut=cut[use],actual=points[use],cost=ref[use],ids=np.flatnonzero(use),attempted=len(use),cycles=cycles,**y)
def make_octo(ride,b):
    # Loading historical labels does not feed them to the operational forecasters.
    sys.path.insert(0,str(OLD/'physical-bridge'))
    from video import load
    data,blocks,sch=load(ride);s=sch[b];block=blocks[b]
    c=s[:,1].reshape(-1,6);cut=c-.020
    target=np.load(OLD/'physical-capture/stereo_matches.npy')[b] if ride=='calibration' else np.load(OLD/'physical-bridge'/f'long-stereo-{b}.npy')
    it=data['imu_t'];v,good=features(it,data['gyro'],it,data['acceleration'],data['low_t'],np.c_[data['q'][:,:12],data['dq'][:,:12],data['forces']],data['command_t'],np.c_[data['lx'],data['ly'],data['rx'],data['ry']],cut.ravel(),[.008,.008,.12])
    return pack(c,cut,block.left_s.reshape(-1,6,3),-target.astype(float).reshape(-1,6,3),v,good,np.empty(0))
def main(stage):
    d=H/'data';d.mkdir(exist_ok=True)
    if stage in ('train','validation','holdout'):
        jobs=SPLIT[stage]
    else:jobs=[('calibration',i) for i in range(4)] if stage=='octodev' else [('calibration',4),('calibration',5)]+[('holdout',i) for i in range(6)]
    for job in jobs:
        name=job if isinstance(job,str) else f'{job[0]}-{job[1]}'
        p=d/(name+'.npz')
        if p.exists():continue
        a=make_gt(job) if isinstance(job,str) else make_octo(*job)
        np.savez_compressed(p,**a);print(name,len(a['ids']),int(a['attempted']),flush=True)
if __name__=='__main__':main(sys.argv[1])
