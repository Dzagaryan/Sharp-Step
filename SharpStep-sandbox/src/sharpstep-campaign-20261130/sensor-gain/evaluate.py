"""Paired restoration and causal gain schedules. Only last captures enter gain choice."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys
import cv2
import numpy as np
import torch

from sensor import HERE, PROFILES, ideal, record
BASE=HERE.parent
sys.path.insert(0,str(BASE/"cfa-camera-transfer"))
from raw_camera.runtime import RawCamera
from raw_camera.history import History
from raw_camera.mosaic import mhc, to8
sys.path.insert(0,str(BASE/"embedded-camera"))
from native import denoise as filtered
from raw_camera.mosaic import SITES


def mosaic(rgb):
    out=np.empty(rgb.shape[:2],dtype=rgb.dtype)
    for y,x,c in SITES:
        out[y::2,x::2]=rgb[y::2,x::2,c]
    return out


class Stream:
    def __init__(self,model):
        self.model=model
        self.history=History()
        self.last=None
        self.mode=None

    def choose(self,rule,profiles,frame):
        if isinstance(rule,int):
            return rule
        if rule=="cycle":
            return tuple(PROFILES)[frame%4]
        if self.last is None:
            return 2000
        peak,clip=self.last
        if clip>.005:
            peak*=2
        allowed=[iso for iso,p in profiles.items() if peak<=.75*p["electrons_to_white"]]
        if not allowed:
            return min(profiles)
        if rule=="headroom":
            return max(allowed)
        return min(allowed,key=lambda iso:profiles[iso]["read_e"])

    @torch.inference_mode()
    def process(self,code,iso,profile,dose,ms):
        gain=profile["gain_dn_per_e"]
        electrons=(code.astype("f4")-profile["black_dn"])/gain
        clip=float(np.mean(code==profile["white_dn"]))
        self.last=(float(np.quantile(electrons,.99)),clip)
        self.mode=iso
        array=to8(electrons*(255./dose))
        direct=to8(mhc(array))
        b=to8(mhc(filtered(array,dose,profile["read_e"])))
        past=self.history.update(b,dose)
        packed=np.concatenate((direct,b,past),axis=-1)
        x=torch.from_numpy(packed).permute(2,0,1)[None].to(torch.float32,memory_format=torch.channels_last)
        calibration=torch.tensor([[np.log2(dose*8/ms/200)/3,(ms-12)/8]],dtype=torch.float32)
        out=self.model(x,x[:,6:9],calibration)[0].mul(255).round().clamp(0,255).byte().permute(1,2,0).numpy()
        return (b,out),clip


def score(rgb,target):
    residual=(rgb.astype("f4")-target)**2
    dark=target.mean(axis=-1)<32
    return [float(residual.mean()),float(residual[dark].sum()),int(dark.sum()*3)]


def worker(lane):
    cores,jobs=lane
    os.sched_setaffinity(0,{cores})
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p=BASE/"cfa-camera-transfer"
    models={"train":RawCamera().model,"holdout":torch.jit.load(str(p/"anchored-student/parents/holdout.pt")).eval()}
    measured={int(k):v["measured"] for k,v in json.loads((HERE/"calibrations.json").read_text()).items()}
    ideal_profiles={iso:ideal(iso) for iso in PROFILES}
    for mi,mission,fold,start in jobs:
        path=HERE/"scores-all-sites"/mission/f"{start}.json"
        if path.exists():
            continue
        with np.load(p/"data/test"/mission/f"{start}.npz") as source:
            clean=source["sharp"]
        scene=np.stack([mosaic(c) for c in clean]).astype("f4")/255
        data={}
        for scenario in ("dark","changing"):
            seed=[871154,mi,start,int(scenario=="changing")]
            rng=np.random.default_rng(seed)
            plateau=rng.permutation([40,125,3500,18000])
            doses=np.full(12,125) if scenario=="dark" else np.repeat(plateau,3)
            rules={str(k):k for k in PROFILES}
            if scenario=="changing":
                rules.update(headroom="headroom",read_opt="read_opt",cycle="cycle")
            rules["truth_2000"]=2000
            sources={name:Stream(models[fold]) for name in rules}
            results={k:[] for k in rules}
            for i,dose in enumerate(doses):
                photons=rng.poisson(scene[i]*dose)
                pixel=rng.normal(size=photons.shape)
                row=rng.normal(size=(len(photons),1))
                codes={iso:record(photons,pixel,row,iso) for iso in PROFILES}
                for name,rule in rules.items():
                    settings=ideal_profiles if name=="truth_2000" else measured
                    obj=sources[name]
                    mode=obj.choose(rule,settings,i)
                    pair,saturation=obj.process(codes[mode],mode,settings[mode],dose,12)
                    metrics=[score(rgb,clean[i]) for rgb in pair]
                    results[name].append(dict(iso=mode,dose=int(dose),clip=saturation,classic=metrics[0],compact=metrics[1]))
            data[scenario]=results
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,allow_nan=False)+"\n")
        tmp.replace(path)
        print(mission,start,flush=True)


def main():
    des=json.loads((BASE/"cfa-camera-transfer/design.json").read_text())
    missions=sorted([m for f in des["folds"].values() for m in f])
    jobs=[(i,m,"holdout" if m in des["folds"]["train"] else "train",s)
          for s in des["test"] for i,m in enumerate(missions)]
    cores=(24,25,26,27)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(worker,[(c,jobs[j::len(cores)]) for j,c in enumerate(cores)]))


if __name__=="__main__":
    main()
