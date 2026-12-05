"""Measure optical and body-model assumptions using geometry only on the evaluator side."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from setup import D, read, write
from policy import F,U,V

def distribution(values):
    values=np.asarray(values,dtype=float)
    return dict(n=len(values),mean=float(values.mean()),p50=float(np.median(values)),p95=float(np.percentile(values,95))) if len(values) else dict(n=0)

def calculate(split):
    d=D/split
    design=read(d/'design.json')
    result={}
    for arm in design['arms']:
        localization=[]
        possible=0
        all_images=0
        depth=[]
        pred=[]
        ages=[]
        contrast=[]
        for c in design['clips']:
            src=d/'runs'/c['clip_id']/arm/'vision'
            aud=read(src/'audit.json')
            with np.load(src/'observations.npz') as z:
                ts=z['clocks']
                rot=Rotation.from_quat(z['orientation'][:,[1,2,3,0]])
                rays=rot.inv().apply(z['world_target']-z['position'])
                xy=np.array([U-F*rays[:,1]/rays[:,0],V-F*rays[:,2]/rays[:,0]]).T
                begin=c['packet']['issue'];end=c['packet']['start']+.74
                mask=(ts>=begin-1e-10)&(ts<=end+1e-10)
                depth.extend(abs(np.maximum(.4,c['depth']-.14*np.maximum(0,ts[mask]-.30))-rays[mask,0]))
                for row in aud['images']:
                    at=row['center']
                    if not begin-1e-10<=at<=end+1e-10:continue
                    i=int(round(200*at))
                    assert abs(ts[i]-at)<1e-8
                    all_images+=1
                    visible=rays[i,0]>0 and np.all(abs(xy[i]-[U,V])<=[U,V])
                    possible+=int(visible)
                    if row['ok']:
                        localization.append(np.linalg.norm(xy[i]-row['xy']))
                        contrast.append((row['ready']-at)*1000)
                for row in aud['writes']:
                    t=row['t']
                    if not begin-1e-10<=t<=end+1e-10 or row['frame']<0:continue
                    i=int(round(200*t))
                    ages.append((t-row['center'])*1000)
                    pred.append(abs(F*np.tan(row['angle'])-(xy[i,0]-U)))
        result[arm]=dict(image_centers=all_images,visible_centers=possible,centroid_xy_err_px=distribution(localization),
                         tracked_x_current_err_px=distribution(pred),nominal_range_abs_err_m=distribution(depth),
                         obs_at_command_ms=distribution(ages),frame_center_to_ready_model_ms=distribution(contrast))
    write(d/'geometry_checks.json',result)
if __name__=='__main__':calculate(sys.argv[1])
