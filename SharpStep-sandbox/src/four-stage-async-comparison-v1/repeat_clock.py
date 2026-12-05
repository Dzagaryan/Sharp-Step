"""Dedicated alternating B/V single-CPU replay. Keep all timed frames and verify pixels."""
import sys
import json
import hashlib
import os
from pathlib import Path
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"four-stage-rates-optics-v1"
sys.path.insert(0,str(BASE))
from timing import PROFILES, observe, Profile, StreamPredictor

def main():
    os.sched_setaffinity(0,{19});cv2.setNumThreads(1)
    path=HERE/"clock";path.mkdir(exist_ok=True)
    for route in range(51,61):
        model=StreamPredictor(route)
        with np.load(BASE/"acquisitions"/f"{route}.npz") as ar:
            src={k:ar[k] for k in ("frame_id","time","raw8","raw20")}
        cases=[(cfg,adaptive) for cfg in PROFILES for adaptive in (True,False)]
        for idx in np.random.default_rng(1046+route).permutation(len(cases)):
            cfg,adaptive=cases[idx];pr=Profile(*cfg)
            tag=("adaptive" if adaptive else "fixed")+"_"+"-".join(map(str,cfg[:3]))+f"_d{cfg[3]}_p{cfg[4]}"
            fname=path/f"{route}_{tag}.json"
            for arm in "BV":
                for k in (0,1,2):observe(model,arm,pr,src["time"][k],src,k,adaptive)
            rows={"B":[],"V":[]}
            for rep in range(3):
                hashes={arm:hashlib.sha256() for arm in "BV"}
                for k,t in enumerate(src["time"]):
                    order="BV" if (route+k+rep+idx)%2 else "VB"
                    for arm in order:
                        rgb,values=observe(model,arm,pr,t,src,k,adaptive)
                        rows[arm].append([rep,*values]);hashes[arm].update(rgb)
                for arm in 'BV':
                    old=json.loads((BASE/"scores"/str(route)/(arm+"_"+tag+".json")).read_text())
                    assert hashes[arm].hexdigest()==old["output_sha256"]
            cols=["rep","frame","exposure_ms","pre_ms","post_ms","post_thread_ms","wait_ms","total_to_rgb_ms"]
            fname.write_text(json.dumps(dict(columns=cols,rows=rows),separators=(",",":"))+"\n")
        print(route,flush=True)

if __name__=="__main__":main()
