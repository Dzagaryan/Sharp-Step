from pathlib import Path
import cv2
import importlib.util
import json
import numpy as np
import os
import sys
import tarfile
import torch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
s=importlib.util.spec_from_file_location('repeatability_model',BASE/'camera-domain-training/evaluate.py')
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)
def score(image,ref,mask):
    e=(image-ref)**2
    return float(10*np.log10(255**2/max(.000001,e[mask].mean())))
def main():
    os.sched_setaffinity(0,{16,17});torch.set_num_threads(2);cv2.setNumThreads(1)
    folds=json.loads((BASE/'camera-domain-training/folds.json').read_text())
    nets={s:ev.nets_for(s) for s in folds}
    out=[]
    for p in sorted((HERE/'eligibility').glob('*.json')):
        design=json.loads(p.read_text());tag=design['tag'];use=design['loose']['independent']
        if not use:
            continue
        training='train' if tag in folds['holdout'] else 'holdout'
        ca,cam=ev.read(ev.CACHE/tag,'hdr_front',['timestamp']);sa,imu=ev.read(ev.CACHE/tag,'stim320_imu',['timestamp','ang_vel'])
        t0=cam['timestamp'][0];ts=cam['timestamp']-t0;ti=imu['timestamp']-t0
        stim=(ev.frame(ca)*ev.frame(sa).inv()).apply(imu['ang_vel'])
        K=np.array(ca['camera_info']['K'],dtype=float).reshape(3,3);K[:2]/=4;K[:2,2]-=.375
        X,Y=cv2.fisheye.initUndistortRectifyMap(K,np.array(ca['camera_info']['D']),np.eye(3),K,(480,320),cv2.CV_32FC1)
        X,Y=X[52:268,48:432],Y[52:268,48:432];K[0,2]-=48;K[1,2]-=52
        with tarfile.open(ev.CACHE/tag/'hdr_frames.tar') as arc:
            # The strict result is kept even when the looser non-overlap ordering selects a neighbour.
            for anchor in sorted(set(use)|set(design['strict']['independent'])):
                idx=np.arange(anchor-3,anchor+7);colors=[]
                for i in idx:
                    blob=arc.extractfile(f'hdr_front/{i:06d}.jpeg').read()
                    rgb=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_COLOR)[:,:,::-1].astype('f4')/255.
                    lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                    colors.append(cv2.remap(cv2.resize(lin,(480,320),interpolation=cv2.INTER_AREA),X,Y,cv2.INTER_LINEAR)*255.)
                colors=np.stack(colors);angles=ev.attitude(ti,stim,ts[idx[3:]])
                transforms=[K@(angles[0].inv()*a).as_matrix()@np.linalg.inv(K) for a in angles]
                raw=colors[:4].round().clip(0,255).astype('u1')
                arms=dict(identity=raw[-1],gaussian=cv2.GaussianBlur(raw[-1],(0,0),.6))
                for l,ms in ev.data.LEVELS:
                    inputs=ev.data.bank(raw,l,ms);arms['photon_'+str(l)]=inputs[-1,:,:,3:6]
                    for name in ('prior','trained','noise2noise'):
                        arms[name+'_'+str(l)]=ev.compact(nets[training][name],inputs,l,ms)[-1]
                obs={}
                for method,flag in (('unaligned',None),('gyro-nearest',cv2.INTER_NEAREST),('gyro-linear',cv2.INTER_LINEAR),('gyro-ecc',cv2.INTER_LINEAR)):
                    frames=[];valid=np.ones((216,384),'u1')
                    for j,img in enumerate(colors[4:]):
                        H=transforms[j+1]
                        mask=np.ones((216,384),'u1')
                        if flag is not None:
                            img=cv2.warpPerspective(img,H,(384,216),flags=flag);mask=cv2.warpPerspective(mask,H,(384,216),flags=cv2.INTER_NEAREST)
                        if method=='gyro-ecc':
                            # Estimate subpixel translation from a separate band of the original-frame image.
                            # Only the central/lower held-out band contributes to this sensitivity outcome.
                            a=cv2.cvtColor(colors[3],cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
                            try:
                                _,aff=cv2.findTransformECC(a[12:96,16:-16],b[12:96,16:-16],np.eye(2,3,dtype='f4'),cv2.MOTION_TRANSLATION,(3,60,.00001))
                            except cv2.error:
                                aff=np.eye(2,3,dtype='f4')
                            if np.linalg.norm(aff[:,2])>2.5:
                                aff=np.eye(2,3,dtype='f4')
                            img=cv2.warpAffine(img,aff,(384,216),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                            mask=cv2.warpAffine(mask,aff,(384,216),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
                        frames.append(img);valid&=mask
                    mask=valid.astype(bool);mask[:100]=False;mask[-12:]=False;mask[:,:12]=False;mask[:,-12:]=False
                    f=np.stack(frames);halves=[f[::2].mean(0),f[1::2].mean(0)]
                    # Reject temporally inconsistent 12-pixel tiles based only on the disjoint reference halves.
                    disagreement=np.abs(halves[0]-halves[1]).mean(2)
                    tiles=disagreement.reshape(18,12,32,12).mean((1,3))
                    stable=mask&np.repeat(np.repeat(tiles<1.5,12,0),12,1)
                    out_methods={}
                    for key,v in arms.items():
                        img=v.astype('f4')
                        out_methods[key]=[score(img,ref,stable) for ref in [f.mean(0),*halves]] if stable.any() else []
                    obs[method]=dict(valid_fraction=float(stable.sum()/mask.sum()),stable_pixels=int(stable.sum()),
                        two_halves_db=score(halves[0],halves[1],stable) if stable.any() else None,algorithms=out_methods)
                out.append(dict(mission=tag,anchor=anchor,strict=anchor in design['strict']['independent'],training=training,results=obs))
    (HERE/'reference-results.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    main()
