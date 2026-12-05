"""Fixed diagnostic: compare a rotation-only gyro integrator across 10/200 Hz and 0/20 ms delivery.
Uses a zero-order hold, no GT pose, no command, no fitted motion model and no translation.
All four profiles have the same optical deadline and frozen calibrated image decoder.
"""
import csv
import json
import pickle
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import t as student

outdir=Path(__file__).resolve().parent
runs=outdir.parents[1]
training=runs/'trajectory-wiener-cnn-v1'
series=runs/'north-star-preview-shape-confirm-v1'
sys.path.insert(0,str(training))
from calibrated import apply
from experiment import models, metrics
sys.path.insert(0,str(runs/'north-star-fast-turn-preview-map-transfer-dev-v1'))
from measure import compare_geometry, relative
from operator_map import subposes

def rotation_path(times, omega, center, read_lag):
    close=center+.010
    allowed=times+read_lag<=close+1e-12
    times,omega=times[allowed],omega[allowed]
    queries=center+np.array([-.01,-.005,0,.005,.01])
    path=[Rotation.identity()]
    for begin,end in zip(queries[:-1],queries[1:]):
        nodes=np.r_[begin,times[(times>begin+1e-12)&(times<end-1e-12)],end]
        orientation=path[-1]
        for lo,hi in zip(nodes[:-1],nodes[1:]):
            idx=np.searchsorted(times,lo+1e-12,side='right')-1
            assert idx>=0 and times[idx]+read_lag<=close+1e-12
            orientation=orientation*Rotation.from_rotvec(omega[idx]*(hi-lo))
        path.append(orientation)
    relative_rotation=(path[2].inv()*Rotation.concatenate(path)).as_rotvec()
    return np.column_stack((np.zeros((5,3)),relative_rotation))

ref_rows=list(csv.DictReader((outdir/'frames.csv').open()))
ref={(r['clip'],int(r['frame'])): r for r in ref_rows if r['moment']=='close' and r['mode']=='sensors_plan'}
model=models()['rapid']
with (training/'strength.pkl').open('rb') as f: calibration=pickle.load(f)['rapid']
out=[]
for bank in sorted((series/'images').glob('*.npz')):
    clip=bank.stem
    folder=series/'physical'/clip
    native=json.loads((series/'scores'/f'{clip}.json').read_text())
    with np.load(folder/'physics/trajectory.npz') as z, np.load(bank) as frames, np.load(folder/'shutter-poses.npz') as oracle:
        times,omega=z['time_s'],z['imu'][0,:,:3]
        assert np.allclose(np.diff(times),.005)
        for row in native['rows']:
            i=row['frame']; center=row['center']; base=ref[clip,i]
            raw,sharp=frames[f'raw_{i}_20'],frames[f'sharp_{i}']
            truth=relative(oracle,20,i)
            for rate,stride in [(10,20),(200,1)]:
                for lag in (0.,.02):
                    pose=rotation_path(times[::stride],omega[::stride],center,lag)
                    img=apply(model,calibration,raw,pose,True)
                    p,s=metrics(img,sharp)
                    path=subposes(pose,oracle['times_ms20'][i]-center)
                    err=compare_geometry(path,truth)['w2_mse']
                    out.append(dict(family=native['family'],clip=clip,frame=i,rate=rate,lag_ms=int(lag*1000),psnr=p,ssim=s,w2_mse=err))
assert len(out)==54*4
with (outdir/'gyro.csv').open('w') as f:
    w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
summary={}
for profile in [(10,20),(10,0),(200,20),(200,0)]:
    batch=[r for r in out if (r['rate'],r['lag_ms'])==profile]; families=sorted({r['family'] for r in batch})
    summary[str(profile)]={}
    for field in ['psnr','w2_mse']:
        g=[];diff=[]
        for fam in families:
            vals=[r for r in batch if r['family']==fam]
            a=np.mean([r[field] for r in vals]); b=np.mean([float(ref[r['clip'],r['frame']][field]) for r in vals])
            if field=='w2_mse':a,b=np.sqrt(a),np.sqrt(b)
            g.append(a);diff.append(a-b)
        m=np.mean(diff);h=student.ppf(.975,8)*np.std(diff,ddof=1)/3
        summary[str(profile)][field]=[float(np.mean(g)),float(m),float(m-h),float(m+h)]
print(json.dumps(summary,indent=1))
(outdir/'gyro-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
