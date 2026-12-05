import json,hashlib,sys,os
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;runs=here.parent
sys.path[:0]=[str(runs/"north-star-observed-light-pre-v1"),str(runs/"north-star-readout-bench-v1"),str(runs.parent/"control_gs")]
from light_policy import observe
from optimized import filter_rgb_exact
from photon_restore import filter_rgb
import cv2
cv2.setNumThreads(1)
old=runs/"north-star-light-switch-live-v1"
def check(job):
 cpu,row=job;os.sched_setaffinity(0,{cpu});p=old/"cases"/"-".join(row)
 with np.load(p/"vision/camera.npz") as z:rgb=z["raw_rgb"]
 frames=json.loads((p/"vision/camera.json").read_text())["frames"]
 diff=0;largest=0
 for f,im in zip(frames,rgb,strict=True):
  ms=f["exposure_ms"];light=np.exp(observe(im,ms)[0]);a=filter_rgb(im,light,ms);b=filter_rgb_exact(im,light,ms)
  diff+=int(np.count_nonzero(a!=b));largest=max(largest,int(np.abs(a.astype("i2")-b).max()))
 return dict(row=row,count=rgb.size,differing=diff,max_abs=largest)
if __name__=="__main__":
 rows=json.loads((old/"design.json").read_text())["order"];cpus=(0,2,4,6)
 with ProcessPoolExecutor(max_workers=4) as ex:
  z=list(ex.map(check,[(cpus[i%4],row) for i,row in enumerate(rows)]))
 diff=sum(x["differing"] for x in z)
 (here/"post-backend.json").write_text(json.dumps(dict(backend="columns_exact" if diff==0 else "source",differing=diff,total=sum(x["count"] for x in z),rows=z),indent=1)+"\n")
