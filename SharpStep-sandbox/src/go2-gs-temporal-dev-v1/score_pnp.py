"""Registered full-RGB PnP comparison and separate ground-truth diagnostics."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from pnp_temporal import PnPTemporal,FLU_TO_CAMERA,HERE,reprojection,transform_seed
from temporal_photon_gs import source,oracle_maps,grayscale,reference_tracks,measure
from temporal_causal_gs import MotionInitializer

def produce(clip,ms):
    src=source(clip)
    if ms==8:
        with np.load(src/"vision/frames.npz") as f:raw=f["raw"]
    else:
        with np.load(HERE/f"{clip}-2ms.npz") as f:raw=f["raw"]
    outputs={}
    for method in (("P","PC") if int(clip)%2 else ("PC","P")):
        for warm in (True,False):
            net=PnPTemporal();forecaster=MotionInitializer(src,ms,"C") if method=="PC" else None
            poses=[];images=[];events=[];times=[];depths=[]
            for i,rgb in enumerate(raw[:5] if warm else raw):
                start=perf_counter_ns()
                prior=transform_seed(forecaster,i) if forecaster is not None else None
                im,g,record,z=net.restore(rgb,ms,prior)
                dt=(perf_counter_ns()-start)*1.e-6
                if not warm:
                    images.append(im);poses.append(g);events.append(record);times.append(dt);depths.append(z)
            if not warm:
                outputs[method]={"rgb":np.stack(images),"poses":poses,"events":events,"times_ms":times,"z":depths}
    # Inference is finished before any RGB targets or physical-state labels are read.
    with np.load(src/"vision/frames.npz") as f:
        trace={k:f[k] for k in ("target","depth_z_m","origin","rotation")}
    aspects={};evals={}
    for method,record in outputs.items():
        rows=[];maps=[];angles=[];translations=[]
        for i,g in enumerate(record["poses"]):
            if i==0 or g is None:continue
            r=trace["rotation"];o=trace["origin"]
            rot=FLU_TO_CAMERA@(r[i-1].T@r[i])@FLU_TO_CAMERA.T;t=FLU_TO_CAMERA@(r[i-1].T@(o[i]-o[i-1]))
            angles.append(float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(g[:3,:3]@rot.T)[0]))))
            translations.append(float(np.linalg.norm(g[:3,3]-t)))
            true_map,valid=oracle_maps(trace,i,i-1)
            estimated=reprojection(record["z"][i],g)[0];mask=valid[::4,::4]&(trace["depth_z_m"][i,::4,::4]<=1.)
            maps.append(np.linalg.norm(estimated[::4,::4]-true_map[::4,::4],axis=-1)[mask])
        for first in (0,12,24):
            w=slice(first,first+12);s=trace["target"][w];im=record["rgb"][w]
            truth,_,_=reference_tracks(grayscale(s[:1])[0],trace["depth_z_m"][w],trace["origin"][w],trace["rotation"][w],max_depth=1.)
            m=measure(im,s,truth)
            mse=((im.astype(np.float32)-s.astype(np.float32))**2).mean((1,2,3))
            m["psnr_full"]=float(np.mean(-10*np.log10((mse/255**2).clip(1e-12))))
            rows.append({"first":first,"scores":{method:m}})
        maps=np.concatenate(maps) if maps else np.array([])
        aspects[method]=dict(events=record["events"],times_ms=record["times_ms"],booted=1,
            map_error_median_px=float(np.median(maps)) if len(maps) else None,map_error_p90_px=float(np.quantile(maps,.9)) if len(maps) else None,
            rotation_error_deg=angles,translation_error_m=translations,accepted=len(angles),n_map_pixels=len(maps))
        evals[method]=rows
    return dict(ms=ms,clip=clip,quality=evals,diagnostics=aspects,
                mean_absolute_pixel_difference_P_vs_PC=float(np.abs(outputs['P']['rgb'].astype(np.int16)-outputs['PC']['rgb']).mean()))


if __name__=="__main__":
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser();p.add_argument('clip',choices=['01','02','03']);p.add_argument('ms',type=int,choices=(2,8))
    args=p.parse_args()
    r=produce(args.clip,args.ms)
    file=HERE/f"pnp-{args.clip}-{args.ms}ms.json";file.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
