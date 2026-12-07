"""Generate a prospective bank of Go2 routes, retaining every capture and all camera frames."""
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np
from study_data import HERE, PREVIOUS, save_json
import acquisition as ac
import reversal
import build_fresh
import coldstart
from data import read

def design(root, master, count):
    rng=np.random.default_rng(master)
    template=read(PREVIOUS/"design.json")
    used={r["seed"] for table in (PREVIOUS/"routes.json",PREVIOUS/"reversal/routes.json",PREVIOUS.parent/"go2-deblur-multimodal-20261204/routes.json") for r in read(table)}
    worlds=rng.choice(np.arange(710000000+master%1000000,710900000+master%1000000),count,replace=False)
    assert not used.intersection(worlds)
    clips=[]
    for i,world in enumerate(worlds):
        family=f"fusion-{master}-{i:03}"
        sign=(-1)**i
        yaw=float(rng.uniform(.68,1.10))*sign
        vx=float(rng.uniform(.28,.50));vy=sign*float(rng.uniform(.03,.13))
        pose=dict(zip(("x","y","yaw"),map(float,rng.uniform([-.25,-.25,-.25],[.25,.25,.25]))))
        onset=1.48+.04*(i%7)
        for tag,response in (("hold",yaw),("alternate",-yaw if i%3 else 0.)):
            c=dict(template["clips"][0])
            c.update(clip_id=family+"-"+tag,family=family,seed=int(world),scene_seed=int(world)+1000000,
                     split="prospective",surface=("flat","wave","uneven")[i%3],profile=tag,branch=tag,initial_pose=pose,
                     command_waypoints=[[-2,0,0,0],[.32,0,0,0],[.74,vx,vy,yaw],[2.98,vx,vy,yaw],
                                        [3.18,-.4*vx,-vy,-yaw],[3.72,-.4*vx,-vy,-yaw],[4.12,0,0,0],[5,0,0,0]],
                     packet=dict(plan_id=0,issued_sim_s=round(onset-.06,2),apply_sim_s=round(onset,2),end_sim_s=round(onset+.8,2),yaw_rad_s=response))
            clips.append(c)
    spec=dict(template,master_seed=master,clips=clips)
    target=root/"design.json"
    if target.exists() and read(target)!=spec:raise ValueError("Existing route design differs")
    save_json(target,spec)
    rows=[dict(key=c["clip_id"],cid=c["clip_id"],family=c["family"],scene=c["scene_seed"],seed=c["seed"],kind=c["branch"],
               split="prospective",source="render",ids=list(range(8,150)),motion=str(root/"physical"/c["clip_id"]/"physics/trajectory.npz")) for c in clips]
    save_json(root/"routes.json",rows)
    return clips,rows

def build(root, rows):
    # The archived renderer enables symmetric floor lowering for its reversal selector.
    # This is solely a geometry flag. Persist the true cohort name in routes.json.
    build_fresh.ROOT=root
    for_geometry=[dict(r,split="reversal") for r in rows]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build_fresh.build_family,[for_geometry[i:i+2] for i in range(0,len(rows),2)]))
    coldstart.source_for=lambda split:root
    coldstart.build("prospective")

def main():
    if sys.argv[1]=="one":
        out=Path(sys.argv[3])
        reversal.DEST=out.parents[1]
        try:reversal.continuous_capture(sys.argv[2],out)
        except BaseException:
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    root=HERE/"prospective-1";root.mkdir(exist_ok=True)
    spec,rows=design(root,1291206,24)
    if sys.argv[1]=="design":return
    ac.HERE=root
    ac.__file__=str(Path(__file__).resolve())
    with ThreadPoolExecutor(2) as pool:list(pool.map(ac.lane,[(i,spec[i::2]) for i in range(2)]))
    build(root,rows)

if __name__=="__main__":main()
