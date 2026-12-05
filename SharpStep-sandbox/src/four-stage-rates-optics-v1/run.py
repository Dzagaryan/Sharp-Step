"""Replay full-resolution paired arms. Every result file is atomic and resumable."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns, thread_time_ns

import cv2
import numpy as np
from acquisition import HERE, ROOT, IDS
from pipeline import choose_ms, rectify, restore

sys.path[:0] = [str(ROOT/"restoration"), str(ROOT), str(HERE.parent/"four-stage-sensor-streams-v1")]
from streams import StreamPredictor, Profile
from evaluate_feature_tracks import grayscale, reference_tracks, follow_tracks

RATES = [(200,200,200),(10,200,200),(200,20,200),(200,200,10),(50,50,50),(10,20,10)]
CONDS = [(rates, lag, phase) for phase in (0,1) for lag in (0,5,20) for rates in RATES]
FRAMES = "frames"
WINDOWS = "windows"


def psnr(a,b):
    def score(x,y):
        square = cv2.norm(x,y,cv2.NORM_L2SQR)/x.size
        return 10*np.log10(255**2/max(1.e-12,square))
    return [score(a,b),score(a[8:-8,8:-8],b[8:-8,8:-8])]


def project_refs(d):
    truths = []
    for start in (0,12):
        sl=slice(start,start+12)
        ref=grayscale(d["sharp"][sl])
        gt, candidates, z=reference_tracks(ref[0],d["depth"][sl],d["p"][sl],d["r"][sl],max_depth=1.)
        gt=gt[:,z>=.4]
        # Check visibility with object IDs in addition to the shared depth/inside tests.
        xi,yi=np.moveaxis(np.rint(gt).astype(int),-1,0)
        ids=d["ids"][sl][np.arange(12)[:,None],yi,xi]
        gt=gt[:,(ids==ids[0]).all(0)]
        mask = follow_tracks(ref,gt,2.)[0][-1] if gt.shape[1] else np.zeros(0,bool)
        truths.append(gt[:,mask].copy())
    return truths


def track(images, gt):
    n=gt.shape[1]
    if not n: return dict(n=0, retained=0, epe_sum=0.)
    alive, error=follow_tracks(images,gt,2.)
    epe=np.clip(np.nan_to_num(error[-1]*.5,nan=2.),0,2)
    return dict(n=n,retained=int(alive[-1].sum()),epe_sum=float(epe.sum(dtype='f8')))


def score_arm(route,d,truth,model,mode,profile,adaptive,tag):
    raw_seq,final_seq=[],[]
    hashes=hashlib.sha256()
    frames=[]
    close_warm=d["time"][0]+.014
    # Load model and allocate packet tables once outside the measured online path.
    model.predict(mode,close_warm,d["time"][0],profile)
    geom,dx,dy=rectify(d["raw20"][0],np.zeros(6))
    restore(geom,dx,dy,20)
    save = route==51 and tag.endswith("200-200-200_d0_p0")
    rgb_examples=[]
    for k,center in enumerate(d["time"]):
        lock=center-1/30.
        t0=perf_counter_ns()
        pre,_=model.predict("B" if mode=="V" else mode,lock,center,profile)
        expo=choose_ms(pre) if adaptive else 20
        pre_ns=perf_counter_ns()-t0
        opened=center-(8+expo)/2000.
        # Obey the actual readiness of frame bytes and allow V to wait after closure.
        closed=center+(8+expo)/2000.
        raw=d["raw"+str(expo)][k]
        cpu0=thread_time_ns(); beg=perf_counter_ns()
        post,m=model.predict(mode,closed,center,profile)
        after_prediction=perf_counter_ns()
        geom,dx,dy=rectify(raw,post)
        after_geometry=perf_counter_ns()
        rgb=restore(geom,dx,dy,expo)
        encoded=rgb.tobytes()   # Materialise all bytes at the endpoint.
        published=perf_counter_ns()
        cpu_ns=thread_time_ns()-cpu0
        wait=max(0.,(m["ready_s"]-closed)*1000)
        prep_overrun=max(0.,pre_ns/1e6-(opened-lock)*1000)
        raw_q,geom_q,final_q=psnr(raw,d["sharp"][k]),psnr(geom,d["sharp"][k]),psnr(rgb,d["sharp"][k])
        frames.append([int(d["frame_id"][k]),expo,wait,int(m["timeout"]),pre_ns,
                       after_prediction-beg,after_geometry-after_prediction,published-after_geometry,
                       cpu_ns,prep_overrun,*raw_q,*geom_q,*final_q])
        raw_seq.append(cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY))
        final_seq.append(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
        hashes.update(encoded)
        if save and k==0:
            folder=HERE/"examples";folder.mkdir(exist_ok=True)
            for name,img in (("sharp",d["sharp"][k]),("raw",raw),("geom",geom),("full",rgb)):
                cv2.imwrite(str(folder/f"{tag}-{name}.png"),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
    windows=[]
    for j,gt in enumerate(truth):
        start=12*j
        windows.append(dict(first=int(d["frame_id"][start]),
                            raw=track(raw_seq[start:start+12],gt),full=track(final_seq[start:start+12],gt)))
    return dict(route=route,mode=mode,adaptive=adaptive,profile=profile.__dict__,
                frame_columns=["frame","exposure_ms","wait_ms","timeout","pre_ns","post_prediction_ns",
                               "geometry_ns","restore_and_rgb_ns","post_thread_ns","pre_overrun_ms",
                               "psnr_raw","crop8_raw","psnr_geom","crop8_geom","psnr_full","crop8_full"],
                frames=frames,windows=windows,output_sha256=hashes.hexdigest())


def worker(spec):
    route,cpu=spec
    os.sched_setaffinity(0,{cpu})
    cv2.setNumThreads(1)
    with np.load(HERE/"acquisitions"/f"{route}.npz") as archive:d={name:archive[name] for name in archive}
    truths=project_refs(d)
    model=StreamPredictor(route)
    folder=HERE/"scores"/str(route);folder.mkdir(parents=True,exist_ok=True)
    for (rates,lag,phase) in CONDS:
        profile=Profile(*rates,lag,phase)
        suffix="-".join(map(str,rates))+f"_d{lag}_p{phase}"
        for mode in ("A","B","V"):
            if mode=="A" and (rates,lag,phase)!=CONDS[0]:continue
            for adaptive in (False,True):
                policy="adaptive" if adaptive else "fixed"
                tag=f"{mode}_{policy}_{suffix}"
                path=folder/(tag+".json")
                if path.is_file():continue
                res=score_arm(route,d,truths,model,mode,profile,adaptive,tag)
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(res,separators=(",",":"),allow_nan=False)+"\n")
                tmp.replace(path)
    print(f"route {route} complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--jobs",type=int,default=10);parser.add_argument("--cpus",default="0,2,4,6,8,10,12,14,16,18");parser.add_argument("routes",type=int,nargs="*",default=list(range(51,61)))
    args=parser.parse_args();cpus=list(map(int,args.cpus.split(",")))
    with ProcessPoolExecutor(args.jobs) as pool:list(pool.map(worker,[(r,cpus[i%len(cpus)]) for i,r in enumerate(args.routes)]))
