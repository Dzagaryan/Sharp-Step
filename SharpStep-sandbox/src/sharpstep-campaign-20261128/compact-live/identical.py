"""Score both frozen heads offline on a single raw camera stream for each route."""
from pathlib import Path
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'student-restoration/portable'))
import cv2
from scorer import Scorer,causal_fields
from photon_filter import filter_rgb
from measure import read,dump,mse,mpsnr,sha,ServoVision
def summarize(raw,base,ref,outs,boxes):
    x=mse(ref,outs);b=mse(ref,base)
    target=np.array([ServoVision.find_box(v) for v in outs])
    trueyaw=np.clip(-2.4*(boxes-250)/276.,-.7,.7)
    predyaw=np.clip(-2.4*(target-250)/276.,-.7,.7)
    return dict(mean_psnr_db=float(mpsnr(x).mean()),pooled_psnr_db=float(mpsnr(x.mean())),
                mean_gain_db=float((mpsnr(x)-mpsnr(b)).mean()),pooled_gain_db=float(mpsnr(x.mean())-mpsnr(b.mean())),
                potential_mean_box_abs_error_px=float(np.mean(abs(target-boxes))),potential_mean_yaw_abs_error_rad_s=float(np.mean(abs(predyaw-trueyaw))),
                frame_mse=x.tolist(),frame_box_px=target.tolist())
def run():
    import torch
    cv2.setNumThreads(1)
    net=Scorer(threads=2)
    out={}
    for spec in read(HERE/'design.json')['clips']:
        route=spec['clip_id'];p=HERE/'runs'/route/'Photon/vision'
        if not (p/'resource.json').exists():continue
        if (p.parent/'identical-input.json').exists():continue
        with np.load(p/'frames.npz') as z:raw,ref,boxes=[z[k] for k in ('raw','target','box_center_x')]
        with np.load(p/'camera-imu.npz') as z:
            fields,n=causal_fields(z['delivered_s'],z['imu_flu'],(np.arange(len(raw))+.5)/30)
        outs={k:[] for k in ('photon','candidate','rgb')}
        for x,g in zip(raw,fields):
            y=net.predict(x,g,tuple(outs))
            for k,v in y.items():outs[k].append(v)
        outs={k:np.stack(v) for k,v in outs.items()}
        allm={k:summarize(raw,outs['photon'],ref,v,boxes) for k,v in outs.items()}
        dump(p.parent/'identical-input.json',dict(route=route,frozen_modes=allm,counts=n.tolist(),raw_sha256=sha(raw),reference_sha256=sha(ref)))
        print(route,flush=True)
if __name__=='__main__':run()
