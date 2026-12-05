"""Absolute blur proxy from delivered historical S_joint data and a fixed metric scene."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS.parent/'control_gs'))
from servo_motion import ServoMotion, OFFSETS

def read(path):
    return json.loads(path.read_text())

def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def lock_time(center):
    return float(np.floor((center-.020)*200 + 1e-8)/200)

def proxy(poses):
    x,y=np.meshgrid(np.linspace(16,367,9),np.linspace(8,207,5))
    points=np.stack([np.ones(x.size),(191.5-x.ravel())/276,(107.5-y.ravel())/276],axis=1)
    times=np.linspace(-.004,.004,5)
    pred=np.stack([np.interp(times,OFFSETS,col) for col in poses.T],axis=1)
    rotations=Rotation.from_rotvec(pred[:,3:]).as_matrix()
    local=np.einsum('tki,tij->tkj',points[None]-pred[:,None,:3],rotations)
    assert np.all(local[:,:,0]>.01)
    px=-276*local[:,:,1:]/local[:,:,:1]
    width=np.linalg.norm(px[:,None]-px[None,:],axis=-1).max(axis=(0,1))
    return float(np.median(width))

def motion_features(path,centers):
    with np.load(path) as f:
        t=f['time_s']
        imu,joint,stance=[f[k].reshape(len(t),-1) for k in ('imu','joints','contacts_n')]
    head=ServoMotion();j=0;features=[]
    for center in centers:
        lock=lock_time(center)
        while j<len(t) and t[j]<=lock+1e-10:
            head.telemetry(t[j],imu[j,:3],imu[j,3:],joint[j,:12],joint[j,12:],stance[j]);j+=1
        pred=head.predict(center,lock,'S_joint')
        assert head.last_valid and j<len(t) and t[j]>lock
        features.append(proxy(pred))
    return features

def use_short(score,threshold):
    return score>=threshold

def scheduled_turn(events,center,lock):
    received=[e for e in events if e['kind']=='observer_received' and e['sim_s']<=lock+1e-10]
    assert len(received)==1
    packet=received[0]['packet']
    return bool(packet['apply_sim_s']<=center<packet['end_sim_s'] and packet['yaw_rad_s']!=0)
