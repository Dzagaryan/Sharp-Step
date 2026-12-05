from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from evaluate import BASE, Stream, RawCamera, mosaic, score
from sensor import PROFILES, record


def light_schedule(rng,smooth):
    levels=np.array([40,125,3500,18000])
    if smooth:
        return np.exp(np.interp(np.arange(12),[0,5,11],rng.uniform(np.log(40),np.log(18000),3)))
    previous=rng.choice(levels)
    values=[previous]
    for _ in range(11):
        if rng.random()<.25:
            previous=rng.choice(levels[levels!=previous])
        values.append(previous)
    return np.asarray(values)


def worker(args):
    core,files=args
    os.sched_setaffinity(0,{core})
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    camera=BASE/"cfa-camera-transfer"
    models={"train":RawCamera().model,"holdout":torch.jit.load(str(camera/"anchored-student/parents/holdout.pt")).eval()}
    profiles={int(k):v["measured"] for k,v in json.loads((HERE.parent/"calibrations.json").read_text()).items()}
    two={k:profiles[k] for k in (800,2000)}
    for mi,path,fold in files:
        dest=HERE/"scores"/path.parent.name/path.with_suffix(".json").name
        if dest.exists():
            continue
        with np.load(path) as a:
            clean=a["sharp"]
        scene=np.stack([mosaic(rgb) for rgb in clean]).astype("f4")/255
        data={}
        for scenario in ("jumps","smooth"):
            rng=np.random.default_rng([181906,mi,int(path.stem),int(scenario=="smooth")])
            doses=light_schedule(rng,scenario=="smooth")
            arms=[*(str(i) for i in PROFILES),"headroom","two","oracle"]
            streams={k:Stream(models[fold]) for k in arms}
            outcomes={k:[] for k in arms}
            for i,dose in enumerate(doses):
                mean=scene[i]*dose
                shots=rng.poisson(mean)
                pixel=rng.normal(size=mean.shape)
                row=rng.normal(size=(len(shots),1))
                codes={iso:record(shots,pixel,row,iso) for iso in PROFILES}
                for name,obj in streams.items():
                    if name=="oracle":
                        allowed=[iso for iso,p in profiles.items() if np.quantile(mean,.99)<=.75*p["electrons_to_white"]]
                        iso=max(allowed) if allowed else 800
                    elif name=="two":
                        iso=obj.choose("headroom",two,i)
                    elif name=="headroom":
                        iso=obj.choose("headroom",profiles,i)
                    else:
                        iso=int(name)
                    pair,clip=obj.process(codes[iso],iso,profiles[iso],dose,12)
                    scores=[score(rgb,clean[i]) for rgb in pair]
                    outcomes[name].append(dict(dose=float(dose),iso=iso,clip=clip,classic=scores[0],compact=scores[1]))
            data[scenario]=outcomes
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,allow_nan=False)+"\n")
        tmp.replace(dest)
        print(path.parent.name,path.stem,flush=True)


def main():
    p=BASE/"cfa-camera-transfer"
    design=json.loads((p/"design.json").read_bytes())
    files=sorted((p/"anchored-student/fresh/raw").glob("*/*.npz"))
    missions=sorted(design["folds"]["train"]|design["folds"]["holdout"])
    assert len(files)==72 and all(len([f for f in files if f.parent.name==m])==9 for m in missions)
    todo=[(missions.index(f.parent.name),f,"holdout" if f.parent.name in design["folds"]["train"] else "train") for f in files]
    cores=(24,25,26,27)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(worker,[(c,todo[i::4]) for i,c in enumerate(cores)]))


if __name__=="__main__":
    main()
