"""After the primary physical bound, separate the causal angle threshold and ordinary RGB classification."""
import argparse,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import run
from lamp_detector import detect

def one(task):
    tag,kind,core,scores=task;os.sched_setaffinity(0,{core})
    orig=run.read(scores/("chroma-confirm-"+tag+"-"+kind+".json"));name=orig["name"]
    folder=run.SOURCE/"cases"/f"{name}-right-R8x-{kind}"
    spec=next(v for v in run.read(run.SOURCE/"design.json")["clips"] if v["clip_id"]==name)
    with np.load(folder/"vision/exposure-clock.npz") as z:t=z["subframe_native_s"].reshape(-1);ack=z["ack_native_s"];opening=z["open_native_s"]
    with np.load(folder/"physics/trajectory.npz") as z:
        tt=z["time_s"];cp=z["camera_position_m"][0];cq=z["camera_orientation_wxyz"][0]
        pp=np.column_stack([np.interp(t,tt,col) for col in cp.T]);rr=Slerp(tt,Rotation.from_quat(cq[:,[1,2,3,0]]))(t).as_matrix()
    world=run.LampWorld(spec["scene_seed"],kind,spec["signal_s"])
    trigger=orig["trigger"];usable=(t>=spec["signal_s"])&np.repeat(ack<=orig["last_safe_s"]+1e-8,24)
    if trigger:usable&=np.repeat(opening>trigger["observed_loss_ack_s"]+1e-8,24)
    box=next(v for v in run.prior.phase.audit.scene_v2.SPEC["objects"] if v["id"]==3)
    corners=np.asarray(list(product(*zip(box["min_m"],box["max_m"],strict=True))))
    possible=np.flatnonzero(usable);orig_counts=np.asarray(orig["original_panel_pixels"]).reshape(-1)
    bounds={str(v):run.min_angle(world,pp,rr,t,possible,orig_counts,v,corners) for v in (1,64)}
    yaw=Rotation.from_euler("z",10*trigger["sign"] if trigger else 0,degrees=True).as_matrix()
    ordinary=[]
    with np.load(folder/"vision/camera.npz") as z:raw=z["raw_rgb"]
    for item in orig["counterfactual"]:
        i=item["i"];subset=slice(24*i,24*i+24)
        corrected=raw[i]
        if item["active"]:
            lin,_,_=world.acquire(t[subset],pp[subset],rr[subset]@yaw)
            corrected=run.prior.phase.audit.independent_noise(lin,spec["scene_seed"],i,8)
        assert run.digest(corrected)==item["rgb"]
        reading=detect(corrected);ordinary.append(dict(i=i,**reading))
    labels=[v["i"] for v in ordinary if v["decision"]=="stop"]
    return dict(name=name,kind=kind,after_actual_loss_arrival_bounds=bounds,ordinary_rgb=ordinary,
                first_ordinary_stop=next(iter(labels),None),first_ordinary_stop_bound_s=float(ack[labels[0]]) if labels else None)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=run.ROOT);p.add_argument("--scores",type=Path,default=run.ROOT/"scores");p.add_argument("--cpus",default="0,2,4,6");a=p.parse_args()
    cpus=[int(v) for v in a.cpus.split(",")];assert len(cpus)<=4
    tasks=[(t,k) for t in ("02","06","08") for k in ("stop","go")]
    with ProcessPoolExecutor(max_workers=len(cpus)) as ex:rows=list(ex.map(one,[(t,k,cpus[i%len(cpus)],a.scores) for i,(t,k) in enumerate(tasks)]))
    (a.out/"diagnostic.json").write_text(run.json.dumps(rows,allow_nan=False,indent=1)+"\n")
