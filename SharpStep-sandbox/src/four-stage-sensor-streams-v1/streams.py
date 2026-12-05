"""Timestamp-gated camera twist estimator for native and recorded Go2 streams."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / 'go2-gs-corpus-v1/motion'
CHANNELS = ('imu', 'enc', 'contact')
DIMS = dict(body=3, target=12, imu=6, enc=24, contact=4)
LAGS = np.array([0., .020, .060])
TOL = 1.e-11


@dataclass(frozen=True)
class Profile:
    imu_hz: int = 200
    encoder_hz: int = 200
    contact_hz: int = 200
    delay_ms: float = 0.
    phase: int = 0
    # Optional triples override common delay or phase in IMU/encoder/contact order.
    delays_ms: tuple | None = None
    phases: tuple | None = None


def read_streams(path):
    with np.load(path) as d:
        def take(name):
            a=d[name]
            return a[0] if a.ndim==3 and len(a)==1 else a
        return dict(body=(d['body_command_issued_s'],d['body_command_available_s'],take('body_command_m_s_rad_s')),
                    target=(d['joint_target_issued_s'],d['joint_target_available_s'],take('joint_target_issued_rad')),
                    imu=(d['imu_measured_s'],d['imu_available_s'],take('imu')),
                    enc=(d['proprioception_measured_s'],d['proprioception_available_s'],take('joints')),
                    contact=(d['proprioception_measured_s'],d['proprioception_available_s'],take('contacts_n')))


def profiled(src, conf):
    result={k:src[k] for k in ('body','target')}
    rates=(conf.imu_hz, conf.encoder_hz, conf.contact_hz)
    delays=conf.delays_ms if conf.delays_ms is not None else (conf.delay_ms,)*3
    phases=conf.phases if conf.phases is not None else (conf.phase,)*3
    for k,hz,delay,phase in zip(CHANNELS,rates,delays,phases,strict=True):
        t,h,v=src[k]
        base=round(1/float(np.median(np.diff(t))))
        if hz<=0 or base%hz or phase not in (0,1) or delay<0:
            raise ValueError((k,hz,delay,phase,base))
        step=base//hz
        ix=slice((step//2)*phase,None,step)
        result[k]=(t[ix],h[ix]+delay*.001,v[ix])
    return result


def wait_until(streams, ends):
    deadline=ends+.025
    need=np.broadcast_to(ends[:,None],(len(ends),3)).copy()
    for j,k in enumerate(CHANNELS):
        t,h,_=streams[k]
        ix=np.searchsorted(t,ends-TOL,side='left')
        need[:,j]=np.inf
        there=ix<len(t)
        need[there,j]=h[ix[there]]
    last=need.max(1)
    return np.maximum(ends,np.minimum(last,deadline)),last>deadline+TOL


def values_at(streams,key,cut,epoch):
    """Interpolate each requested historical value with arrived packets only."""
    n=len(cut)
    if key not in streams or not len(streams[key][0]):
        return np.zeros((n,3,DIMS[key])),np.full(n,.25),np.full(n,-1),np.zeros(n)
    t,h,v=streams[key]
    ix=np.searchsorted(h,cut+TOL,side='right')-1
    last=ix.clip(min=0)
    sample=np.minimum(epoch,t[last])
    ts=sample[:,None]-LAGS
    lo=np.searchsorted(t,ts+TOL,side='right')-1
    hi=np.minimum((lo+1).clip(0,len(t)-1),last[:,None])
    lo=np.minimum(lo.clip(0,len(t)-1),last[:,None])
    delta=t[hi]-t[lo]
    frac=np.divide(ts-t[lo],delta,out=np.zeros_like(ts),where=delta>0).clip(0,1)
    if key in ('body','target','contact'):
        frac[:]=0 # Piecewise constant commands/foot loading.
    val=v[lo]+frac[:,:,None]*(v[hi]-v[lo])
    val[ix<0]=0
    age=np.where(ix<0,.25,np.clip(epoch-t[last],0,.25))
    return val,age,ix,(ix>=0).astype(float)


def command_features(streams,cut,epoch):
    body,body_age,_,body_ok=values_at(streams,'body',cut,epoch)
    q,age,_,ok=values_at(streams,'target',cut,epoch)
    velocity=(q[:,0]-q[:,1]).clip(-1,1)
    slower=(q[:,1]-q[:,2]).clip(-1.5,1.5)
    return np.column_stack([body[:,0],body[:,1],body[:,2],q[:,0],velocity,slower,
                            velocity*np.exp(-age[:,None]/.035),body_age,age,body_ok,ok])


def sensor_features(streams,cut,epoch):
    columns=[]
    for k in CHANNELS:
        v,age,_,ok=values_at(streams,k,cut,epoch)
        if k=='contact':
            v=np.log1p(v.clip(0,500))/5
        cur=v[:,0]
        columns.extend([cur,(cur-v[:,1]),(v[:,1]-v[:,2]),cur*np.exp(-age[:,None]/.020),age,ok])
        if k=='enc':
            speeds=cur[:,12:].reshape(-1,3,4)
        if k=='contact':
            columns.append((speeds*cur[:,None,:]).reshape(len(cut),12))
    return np.column_stack(columns)


@lru_cache(maxsize=1)
def coefficients():
    with np.load(HERE/'weights.npz') as z:
        return {k:z[k] for k in z}


def apply_fit(x,weights,kind):
    return (x-weights[kind+'_center'])@weights[kind+'_beta']+weights[kind+'_mean']


def predict_received_batch(mode,cut,epoch,streams,weights=None):
    if mode not in ('A','B','V'): raise ValueError(mode)
    w=coefficients() if weights is None else weights
    x=command_features(streams,cut,epoch)
    y=apply_fit(x,w,'command')
    if mode!='A':
        y+=apply_fit(sensor_features(streams,cut,epoch),w,'sensor')
    return y


def predict_received(mode,ready_s,epoch_s,streams,weights=None):
    return predict_received_batch(mode,np.array([ready_s]),np.array([epoch_s]),streams,weights)[0]


class StreamPredictor:
    def __init__(self,route):
        self.streams=read_streams(CORPUS/f'{int(route):02d}.npz')
        self.cache={}

    def source(self,profile):
        if profile not in self.cache:self.cache[profile]=profiled(self.streams,profile)
        return self.cache[profile]

    def batch(self,mode,cutoffs,epochs,profile=Profile()):
        cutoffs,epochs=np.broadcast_arrays(np.asarray(cutoffs,float),np.asarray(epochs,float))
        streams=self.streams if mode=='A' else self.source(profile)
        if mode=='V':ready,timeout=wait_until(streams,cutoffs)
        else:ready,timeout=cutoffs,np.zeros(len(cutoffs),bool)
        return predict_received_batch(mode,ready,epochs,streams),ready,timeout

    def predict(self,mode,cutoff_s,epoch_s,profile=Profile()):
        # No sensor arrays are accessed by the command-only point estimator.
        motion,ready,timeout=self.batch(mode,[cutoff_s],[epoch_s],profile)
        keys=('body','target') if mode=='A' else DIMS.keys()
        hist=self.streams if mode=='A' else self.source(profile)
        last={}
        for key in keys:
            t,h,_=hist[key]
            idx=np.searchsorted(h,ready[0]+TOL,side='right')-1
            last[key]=None if idx<0 else (float(t[idx]),float(h[idx]))
        return motion[0],dict(ready_s=float(ready[0]),timeout=bool(timeout[0]),last=last)
