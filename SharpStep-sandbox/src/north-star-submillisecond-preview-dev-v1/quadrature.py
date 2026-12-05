import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from score import HERE, DESIGN, BRANCHES, TileNoise, likelihood, interpolator, integrate, render


def case(pair):
    index,family=pair
    tracks=[]
    for b in BRANCHES:
        with np.load(HERE/"physical"/f"{family}-{b}"/"physics/trajectory.npz") as z:
            tracks.append(interpolator(z,1))
    p,r=tracks[0](np.array([.5/30]))
    seed=next(s["scene_seed"] for s in DESIGN["clips"] if s["family"]==family)
    view=render.Renderer.from_pose(p[0],r[0],seed,True)
    result={}
    for ms in (8,20):
        means={n:np.stack([integrate(view,fn,ms,n) for fn in tracks]) for n in (192,768,1536)}
        decoders={n:likelihood(v,ms) for n,v in means.items()}
        conf={}
        camera=TileNoise(62481317,1000,"serial",pin=False)
        for n,arr in means.items():
            use=(192,768,1536) if n==1536 else (n,)
            tables={k:np.zeros((3,3),int) for k in use}
            for branch in range(3):
                for repeat in range(48):
                    key=10000000+index*100000+ms*1000+branch*48+repeat
                    camera.prepare(key,ms)
                    raw=camera.acquire(arr[branch],key,ms)
                    for k in use:
                        tables[k][branch,decoders[k](raw)]+=1
            for k,m in tables.items():
                conf[f"{k}_observes_{n}"]=dict(correct=int(m.trace()),total=int(m.sum()),confusion=m.tolist())
        camera.close()
        result[ms]=dict(classification=conf,
                        class_range_RMS_rgb8={n:float(255*np.sqrt(np.mean(np.ptp(t,axis=0)**2))) for n,t in means.items()},
                        approximation_vs1536_RMS_rgb8={n:[float(255*np.sqrt(np.mean(x*x))) for x in t-means[1536]] for n,t in means.items() if n!=1536})
    return family,result


def main(dest):
    with ProcessPoolExecutor(3) as ex:
        families=dict(ex.map(case,enumerate(sorted({s['family'] for s in DESIGN['clips']}))))
    totals={}
    for ms in (8,20):
        rows=[v[ms]['classification'] for v in families.values()]
        totals[ms]={k:dict(correct=sum(v[k]['correct'] for v in rows),total=sum(v[k]['total'] for v in rows)) for k in rows[0]}
    dest.write_text(json.dumps(dict(families=families,totals=totals),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=HERE/"quadrature.json")
    main(ap.parse_args().output)
