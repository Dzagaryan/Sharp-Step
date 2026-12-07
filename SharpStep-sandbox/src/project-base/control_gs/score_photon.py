"""Replay the registered photoelectron-aware filter on the saved live-route RGB."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from photon_restore import filter_rgb
from render import write_json
from score_visual_servo import image_metrics

if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    first=args.root.parent/"north-star-integrated-gs-v1"
    design=json.loads((first/"design.json").read_text())
    cv2.setNumThreads(1)
    outcomes=[]
    for clip in design["clips"]:
        for light in design["lights"]:
            for ms in (8,16):
                arm=first/clip["clip_id"]/str(light)/f"fixed{ms}-sensor_live"
                with np.load(arm/"vision/frames.npz") as f:
                    arrays={k:f[k] for k in f.files}
                paths={}
                for mode in ("raw","output"):
                    delay=[]
                    images=[]
                    for obs in arrays[mode]:
                        start=time.perf_counter_ns()
                        images.append(filter_rgb(obs,light,ms))
                        delay.append((time.perf_counter_ns()-start)/1e6)
                    values=dict(arrays,output=np.asarray(images))
                    paths[mode]={"quality":image_metrics(values)["output"],"p95_ms":float(np.quantile(delay,.95))}
                paths["baseline"]=image_metrics(arrays)
                outcomes.append({"clip":clip["clip_id"],"light":light,"exposure_ms":ms,"methods":paths})
    write_json(args.root/"results.json",{"trials":outcomes})
