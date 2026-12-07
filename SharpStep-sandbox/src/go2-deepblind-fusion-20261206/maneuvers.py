"""Independent development and targeted evaluation routes enriched in abrupt manoeuvres."""
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from study_data import HERE, PREVIOUS, save_json
from confirmation_data import build
import acquisition as ac
import reversal
from data import read

def design(root):
    template=read(PREVIOUS/"design.json")
    rng=np.random.default_rng(1262318)
    clips=[];rows=[]
    historical=[PREVIOUS/"routes.json",PREVIOUS/"reversal/routes.json",PREVIOUS.parent/"go2-deblur-multimodal-20261204/routes.json",HERE/"prospective-1/routes.json"]
    used={r["seed"] for f in historical for r in read(f)}
    for i,world in enumerate(rng.choice(np.arange(722200000,722800000),30,replace=False)):
        family=f"maneuver-{i:03}"
        split="development" if i<18 else "targeted"
        assert world not in used
        sign=(-1)**i
        onset=1.36+.04*(i%9)
        vx,vy,yaw=map(float,rng.uniform([.50,.10,.9],[.85,.30,1.65]))
        vy*=sign;yaw*=sign
        pose=dict(zip(("x","y","yaw"),map(float,rng.uniform([-.25,-.25,-.25],[.25,.25,.25]))))
        for tag,response in (("hold",yaw),("alternate",-yaw if (i%4) else 0.)):
            c=dict(template["clips"][0])
            c.update(clip_id=family+"-"+tag,family=family,split=split,seed=int(world),scene_seed=int(world)+1000000,
                     surface=("wave","uneven","flat")[i%3],profile=tag,branch=tag,initial_pose=pose,
                     command_waypoints=[[-2,0,0,0],[.32,0,0,0],[.52,vx,vy,yaw],[.98,vx,vy,yaw],
                                        [1,-.60*vx,-vy,-yaw],[1.30,-.60*vx,-vy,-yaw],
                                        [1.32,.50*vx,vy,yaw],[2.5,.50*vx,vy,yaw],[2.52,0,0,0],
                                        [2.78,0,0,0],[2.8,vx,-vy,-yaw],[3.2,vx,-vy,-yaw],
                                        [3.22,-.60*vx,vy,yaw],[3.60,-.60*vx,vy,yaw],
                                        [3.62,.35*vx,0,-yaw],[4.12,.35*vx,0,-yaw],[4.14,0,0,0],[5,0,0,0]],
                     packet=dict(plan_id=0,issued_sim_s=round(onset-.06,2),apply_sim_s=round(onset,2),end_sim_s=round(onset+.6,2),yaw_rad_s=response))
            clips.append(c)
            rows.append(dict(key=c["clip_id"],cid=c["clip_id"],family=family,scene=c["scene_seed"],seed=c["seed"],kind=tag,split=split,
                             source="render",ids=list(range(8,150)),motion=str(root/"physical"/c["clip_id"]/"physics/trajectory.npz")))
    spec=dict(template,master_seed=1262318,clips=clips)
    target=root/"design.json"
    if target.exists() and read(target)!=spec:raise ValueError("Existing route design differs")
    save_json(target,spec);save_json(root/"routes.json",rows)
    return clips,rows

if __name__=="__main__":
    root=HERE/"maneuvers";root.mkdir(exist_ok=True)
    if sys.argv[1]=="one":
        reversal.DEST=root
        try:reversal.continuous_capture(sys.argv[2],Path(sys.argv[3]))
        except BaseException:
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    clips,rows=design(root)
    ac.HERE=root;ac.__file__=str(Path(__file__).resolve())
    # Separate Isaac caches and CPU affinity from the primary cohort.
    with ThreadPoolExecutor(2) as pool:list(pool.map(ac.lane,[(i+2,clips[i::2]) for i in range(2)]))
    build(root,rows)
