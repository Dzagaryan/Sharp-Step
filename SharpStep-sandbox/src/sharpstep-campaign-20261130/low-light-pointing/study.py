from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import sys
import os
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"temporal-network"))
from inputs import previous,build
sys.path.insert(0,str(BASE/"fast-restoration"))
from portable import Camera
sys.path.insert(0,str(BASE/"pointing-model"))
spec=importlib.util.spec_from_file_location("navigation_target_detector",BASE/"pointing-model/model.py")
detector=importlib.util.module_from_spec(spec);spec.loader.exec_module(detector)
component=detector.component
sys.path.insert(0,str(HERE.parents[2]/"control_gs"))
from render import Renderer,to_uint8
SRC=BASE/"servo-dynamics/test"

def stage_ids(stage):
    d=json.loads((SRC/"design.json").read_text())["clips"]
    return d[:6] if stage=="dev" else d[6:15]+d[36:45]

def lane(job):
    stage,rows,core=job
    os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    scaler=Camera()
    for spec in rows:
        key=spec["clip_id"];dst=HERE/stage/(key+".json")
        if dst.is_file():
            continue
        src=SRC/"runs"/key/"geometry-72-0/vision"
        with np.load(src/"callback-poses.npz") as z:
            ts=z["time_s"];pp=z["position"];rr=Slerp(ts,Rotation.from_quat(z["quat"][:,[1,2,3,0]]))
            cam=Renderer.from_pose(z["origins"][0],z["rotations"][0],spec["scene_seed"],True)
        with np.load(src/"frames.npz") as z:
            sharp=z["target"];prior=z["raw"];truth=z["box_center_x"]
        result={};frames={l:[] for l in (50,200,1000)};dif=[]
        centers=(np.arange(len(truth))+.5)/30
        for i,t in enumerate(centers):
            q=t+((np.arange(48)+.5)/48-.5)*.020
            cp=np.stack([np.interp(q,ts,v) for v in pp.T],1)
            radiance=np.zeros_like(sharp[0],dtype="f8")
            for loc,tr in zip(cp,rr(q).as_matrix()):
                cam.paint(loc,tr);radiance+=cam.linear
            irradiance=(radiance/48.)*np.array(spec["camera_response"])
            for l in frames:
                a,b=[np.random.default_rng(s) for s in np.random.SeedSequence([spec["scene_seed"],i,l,20]).spawn(2)]
                dose=l*20/8
                rgb=to_uint8((a.poisson(dose*irradiance)+b.normal(0,3,irradiance.shape))/dose)
                frames[l].append(rgb)
                if l==1000:
                    dif.append(float(np.abs(rgb.astype("f4")-prior[i]).mean()))
        for l,raw in frames.items():
            raw=np.stack(raw);photo=[previous.optics.filter_rgb_exact(q,l,20) for q in raw]
            color=[previous.restore_color(q) for q in build(photo,l*20/8)["four_detail"]]
            scaler.reset()
            learned=[scaler.process(q,t,l,20) for q,t in zip(raw,centers)]
            ways={}
            for name,out in (("raw",raw),("photon",photo),("classical_four",color),("fast_video",learned)):
                errors={};miss={}
                for sigma in (0.,.75,1.5):
                    obs=[cv2.GaussianBlur(q,(0,0),sigma) if sigma else q for q in out]
                    for limits in ((90,36,25),(75,28,18),(110,44,30),(72,20,12)):
                        code="/".join(map(str,(sigma,*limits)))
                        coords=[component(*cv2.split(q),limits) for q in obs]
                        vals=[min(abs(q[0][0]-gt)/2,32.) if q is not None and np.isfinite(gt) else 32. for q,gt in zip(coords,truth)]
                        errors[code]=vals
                        miss[code]=sum(q is None for q in coords)
                ways[name]=dict(errors=errors,miss=miss,rgb=previous.metric(out,sharp))
            result[l]=ways
        dst.parent.mkdir(exist_ok=True)
        dst.write_text(json.dumps(dict(id=key,n=len(truth),rgb_reproduction_mae=dif,results=result),allow_nan=False)+"\n")
        print(stage,key,flush=True)

if __name__=="__main__":
    stage=sys.argv[1];rows=stage_ids(stage);cores=(18,22,26)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(stage,rows[i::len(cores)],c) for i,c in enumerate(cores)]))
