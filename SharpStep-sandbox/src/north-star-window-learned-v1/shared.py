"""Single split-safe ridge model and pre-window sensor descriptors."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
STAND=RUNS.parent
sys.path.insert(0,str(RUNS/'north-star-absolute-shutter-dev-v1'))
from policy import motion_features,lock_time

COLS=('epe','retention','full','crop')
NAMES=('S_blur_px','gyro_rms_rad_s','acc_fluctuation_rms_m_s2','joint_rms_rad_s')
REF='1'*12
MASKS=sorted({''.join(str(int(i>=j)^flip) for i in range(12)) for j in range(13) for flip in (0,1)}
             |{''.join(str((i//per)%2^flip) for i in range(12)) for per in (1,2,3) for flip in (0,1)})
assert len(MASKS)==30

def read(path):return json.loads(path.read_text())
def save(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def features(path,center):
    lock=lock_time(center)
    blur=motion_features(path,[center])[0]
    with np.load(path) as d:
        t=d['time_s']
        ticks=np.rint(t*200).astype(int)
        imu=d['imu'].reshape(len(t),6);joints=d['joints'].reshape(len(t),24)
    def mask(period):
        arrivals=t+.020
        return (ticks%period==0)&(arrivals>=lock-.200-1e-10)&(arrivals<=lock+1e-10)
    im=imu[mask(20)].astype('f8');q=joints[mask(4),12:].astype('f8')
    assert len(im)>=2 and len(q)>=9
    gyro=np.sqrt(np.mean(np.sum(im[:,:3]**2,axis=1)))
    accel=im[:,3:]-im[:,3:].mean(axis=0)
    return dict(center=float(center),cutoff=lock,vector=[blur,float(gyro),float(np.sqrt(np.mean(np.sum(accel**2,axis=1)))),float(np.sqrt(np.mean(q**2)))],
                imu_observations=len(im),encoders_observations=len(q),
                latest_imu_measured_s=float(t[mask(20)][-1]),latest_joint_measured_s=float(t[mask(4)][-1]))


def fit(records):
    x=np.array([r['features']['vector'] for r in records])
    y=np.array([[r['finite'][m] for m in MASKS] for r in records],dtype=float)
    y-=y[:,MASKS.index(REF):MASKS.index(REF)+1,:].copy()
    params={}
    for k,name in enumerate(COLS):
        use=np.isfinite(y[:,:,k]).all(axis=1); sub=x[use]
        if use.sum()<2: raise ValueError(f'insufficient training support {name}')
        mu=sub.mean(axis=0);sd=sub.std(axis=0);sd[sd<1e-12]=1.
        z=np.clip((sub-mu)/sd,-3,3);loc=z.mean(axis=0);z-=loc
        target=y[use,:,k];origin=target.mean(axis=0)
        w=np.linalg.solve(z.T@z+np.eye(z.shape[1])*len(sub)/4, z.T@(target-origin))
        params[name]=dict(n=int(use.sum()),mean_x=mu.tolist(),sd_x=sd.tolist(),z_offset=loc.tolist(),bias=origin.tolist(),w=w.tolist())
    return params


def predict(params,vector,adaptive):
    result=[]
    for name in COLS:
        p=params[name];y=np.array(p['bias'])
        if adaptive:
            z=np.clip((vector-np.array(p['mean_x']))/p['sd_x'],-3,3)-p['z_offset']
            y+= z@np.array(p['w'])
        result.append(y)
    result=np.stack(result,axis=1)
    assert np.all(result[MASKS.index(REF)]==0.)
    return result


def choice(pred):
    valid=(pred[:,1]>=-.03)&(pred[:,2]>=-.10)&(pred[:,3]>=-.10)
    return MASKS[int(np.argmin(np.where(valid,pred[:,0],np.inf)))]
