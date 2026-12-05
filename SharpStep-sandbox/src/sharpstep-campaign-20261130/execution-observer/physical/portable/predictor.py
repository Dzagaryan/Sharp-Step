"""One frozen predictor. Inputs use published times as an arrival proxy with a fixed sensor guard."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
CUTOFFS=(5,10,20,40,60)
def history(tt,rx,v,t,maxage):
 i=np.searchsorted(rx,t,'right')-1;age=t-tt[i.clip(0)];good=(i>=0)&(age>=-1e-8)&(age<=maxage)
 assert (rx[i.clip(0)][good]<=t[good]+1e-9).all()
 return v[i.clip(0)],good,age
def camera_velocity(s,query):
    imu,gi,ai=history(s['it'],s['irx'],s['iv'],query,s['age_imu'])
    sp,gs,sa=history(s['st'],s['srx'],np.c_[s['v'],s['w']],query,s['age_state'])
    cam=s['basefromcam'].inv()
    linear=cam.apply((sp[...,:3]+np.cross(sp[...,3:],s['lever'])).reshape(-1,3)).reshape(sp[...,:3].shape)
    omega=cam.apply(imu[...,:3].reshape(-1,3)).reshape(linear.shape)
    return np.concatenate((linear,omega),-1),gi&gs,np.maximum(ai,sa)

def propagate(tw,step):
    n=len(tw);rot=R.identity(n);p=np.zeros((n,3))
    for v in tw.transpose(1,0,2):
        inc=R.from_rotvec(v[:,3:]*step/2);p+=(rot*inc).apply(v[:,:3]*step)
        rot=rot*(inc*inc)
    return np.c_[p,rot.as_rotvec()]

def inputs(s,t,old,u,uolder,cut):
    end=t+(cut-5)*.001
    hist=end[:,None]+np.array([-.10,-.05,-.02,0])
    imu,gi,ai=history(s['it'],s['irx'],s['iv'],hist,s['age_imu'])
    prop,gs,ass=history(s['st'],s['srx'],s['prop'],hist,s['age_state'])
    speed,gv,_=history(s['st'],s['srx'],np.c_[s['v'],s['w']],hist,s['age_state'])
    steps=np.minimum(t[:,None]+np.arange(-20,80,5)*.001,end[:,None])
    tw,good,age=camera_velocity(s,steps)
    last,lastok,_=camera_velocity(s,end[:,None])
    integ=propagate(tw,.005);const=propagate(last,.100)
    base=np.column_stack([imu.reshape(len(t),-1),prop.reshape(len(t),-1),speed.reshape(len(t),-1),old,integ])
    valid=gi.all(1)&gs.all(1)&gv.all(1)&good.all(1)&lastok[:,0]
    # Eligibility and audit are per event; no value after the sensor-specific read bound has been used.
    ix=np.searchsorted(s['irx'],hist,'right')-1;js=np.searchsorted(s['srx'],hist,'right')-1
    max_stamp=np.maximum(s['irx'][ix[:,-1].clip(0)],s['srx'][js[:,-1].clip(0)])
    assert np.all(max_stamp[valid]<=end[valid]+1e-10)
    return dict(x=base.astype('f4'),integrated=integ.astype('f4'),constant=const.astype('f4'),max_source_stamp=max_stamp,age_imu_ms=ai[:,-1]*1000,age_state_ms=ass[:,-1]*1000),valid
def content(p,mode):
    if mode=='current':return p['u']-p['old']
    if mode=='prior_change':return p['old']-p['older']
    if mode=='swap_older':return p['older']-p['old']
    return np.zeros_like(p['old'])

def features(p,mode):
    return np.column_stack((p['x'],content(p,mode)))

def pred(p,mode,m):
    x=features(p,mode);return p['integrated']+((x-m['mu'])/m['std']).clip(-12,12)@m['coef']+m['ym']

def getmodel(bank,cut,mode):
    return {k:bank[f'{cut}_{mode}_{k}'] for k in ('mu','std','ym','coef')}

class Predictor:
    def __init__(self, path=None):
        with np.load(path or Path(__file__).with_name('observer.npz'),allow_pickle=False) as z:
            self.bank=dict(z)
    def predict(self,sensors,published_s,cutoff_ms,previous_command,published_command):
        if cutoff_ms not in CUTOFFS:raise ValueError('unsupported event-relative cutoff')
        t=np.atleast_1d(np.asarray(published_s,dtype='f8'))
        prev=np.asarray(previous_command,'f8').reshape(-1,3)
        new=np.asarray(published_command,'f8').reshape(-1,3)
        if len(prev)!=len(t) or new.shape!=prev.shape or not np.isfinite(np.r_[t,prev.ravel(),new.ravel()]).all():
            raise ValueError('expected one finite timestamp and two three-axis command vectors per event')
        raw=dict(sensors)
        for tname,rname in [('it','irx'),('st','srx')]:
            stamps=np.asarray(raw[tname]);available=np.asarray(raw[rname])
            if not len(stamps) or not np.isfinite(np.c_[stamps,available]).all() or (np.diff(available)<0).any() or (available<stamps-1e-8).any():
                raise ValueError('invalid sensor delivery or capture clock')
        if not isinstance(raw['basefromcam'],R):
            raw['basefromcam']=R.from_matrix(raw['basefromcam'])
        xx,eligible=inputs(raw,t,prev,new,prev,cutoff_ms)
        p={**xx,'old':prev,'u':new,'older':prev}
        payload={}
        for arm in ('sensor','current'):
            values=pred(p,arm,getmodel(self.bank,cutoff_ms,arm));values[~eligible]=np.nan;payload[arm]=values
        payload['integrated']=xx['integrated'].astype('f8');payload['integrated'][~eligible]=np.nan
        payload['eligible']=eligible
        return payload
