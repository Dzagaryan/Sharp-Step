"""Remove each digital POST operation with fixed incoming RAW, twist and camera choice."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import cv2
import numpy as np
from run import HERE, Profile, StreamPredictor, choose_ms, rectify, restore, project_refs, track, psnr
from pipeline import X,Y,BORDER, filter_rgb_exact
from summary import interval

CONFIGS=[(200,200,200,0,0),(10,20,10,20,1)]


def only_motion(img,dx,dy,ms):
    step=np.float32(ms/1000./np.sqrt(6.))
    plus=cv2.remap(img,X+dx*step,Y+dy*step,cv2.INTER_LINEAR,borderMode=BORDER)
    minus=cv2.remap(img,X-dx*step,Y-dy*step,cv2.INTER_LINEAR,borderMode=BORDER)
    neighbors=cv2.addWeighted(plus,.5,minus,.5,0.)
    return cv2.addWeighted(img,1.35,neighbors,-.35,0.)


def one(route):
    os.sched_setaffinity(0,{2*(route-51)});cv2.setNumThreads(1)
    pred=StreamPredictor(route)
    with np.load(HERE/"acquisitions"/f"{route}.npz") as archive:d={k:archive[k] for k in archive}
    truth=project_refs(d);result={}
    for values in CONFIGS:
        prof=Profile(*values);suffix="-".join(map(str,values[:3]))+f"_d{values[3]}_p{values[4]}"
        for mode in 'ABV':
            if values!=CONFIGS[0] and mode=="A":continue
            for adaptive in (True,False):
                policy="adaptive" if adaptive else "fixed";tag=f"{mode}_{policy}_{suffix}"
                gray={k:[] for k in ("geom","motion","photon","full")}
                quality={k:[] for k in gray}
                h=hashlib.sha256()
                for i,t in enumerate(d["time"]):
                    pre,_=pred.predict('B' if mode=='V' else mode,t-1/30,t,prof)
                    ms=choose_ms(pre) if adaptive else 20
                    post,_=pred.predict(mode,t+(ms+8)/2000,t,prof)
                    g,dx,dy=rectify(d["raw"+str(ms)][i],post)
                    photon=filter_rgb_exact(g,1000.,ms)
                    full=only_motion(photon,dx,dy,ms)
                    h.update(full.tobytes())
                    frames=dict(geom=g,motion=only_motion(g,dx,dy,ms),photon=photon,full=full)
                    for key,img in frames.items():
                        quality[key].append(psnr(img,d['sharp'][i]))
                        gray[key].append(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY))
                ref=json.loads((HERE/"scores"/str(route)/(tag+".json")).read_text())
                assert h.hexdigest()==ref["output_sha256"]
                scores={}
                for key,imgs in gray.items():
                    stats=[track(imgs[j*12:j*12+12],gt) for j,gt in enumerate(truth)]
                    n=sum(s['n'] for s in stats); q=np.mean(quality[key],axis=0)
                    scores[key]=dict(psnr=q[0],crop8=q[1],epe=sum(s['epe_sum'] for s in stats)/n if n else None,
                                     retention=100*sum(s['retained'] for s in stats)/n if n else None,n=n)
                result[tag]=scores
    return route,result


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool: routes=dict(pool.map(one,range(51,61)))
    out={}
    for tag in routes[51]:
        out[tag]={}
        for a,b in (("photon","geom"),("motion","geom"),("full","photon"),("full","geom")):
            out[tag][a+"_minus_"+b]={k:interval([r[tag][a][k]-r[tag][b][k] for r in routes.values() if r[tag][a][k] is not None]) for k in ("psnr","crop8","epe","retention")}
    (HERE/"post-ablation.json").write_text(json.dumps(dict(routes=routes,deltas=out),indent=2,allow_nan=False)+"\n")
