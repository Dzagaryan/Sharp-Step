import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from envrun import ROOT, OLD
import acquisition as ac
from data import dump, read

def design():
    rng = np.random.default_rng(126205)
    config = read(OLD/"design.json")
    config["master_seed"] = 126205
    clips=[]
    for i,world in enumerate(rng.choice(np.arange(681000000,681900000),18,replace=False)):
        family=f"confirm-{i:02d}"
        yaw=float(rng.uniform(.72,1.08)) * (-1 if i%2 else 1)
        speed=float(rng.uniform(.32,.54))
        onset=1.6+.04*(i%4)
        pose=dict(zip(("x","y","yaw"),map(float,rng.uniform([-.3,-.3,-.2],[.3,.3,.2]))))
        for mode,angular in (("walk",0.),("turn",yaw)):
            clip=dict(config["clips"][0])
            clip.update(clip_id=family+"-"+mode,family=family,split="fresh",seed=int(world),scene_seed=int(world)+1000000,
                        surface=("flat","wave","uneven")[i%3],profile=mode,branch=mode,initial_pose=pose,
                        command_waypoints=[[-2,0,0,0],[.32,0,0,0],[.74,speed,0,0],[3.3,speed,0,0],[4.30,0,0,0],[5,0,0,0]],
                        packet=dict(plan_id=0,issued_sim_s=round(onset-.06,2),apply_sim_s=round(onset,2),end_sim_s=round(onset+.8,2),yaw_rad_s=angular))
            clips.append(clip)
    config["clips"]=clips
    p=ROOT/"design.json"
    if p.exists(): assert read(p)==config
    else: dump(p,config)
    old_seeds={r["seed"] for r in read(OLD/"routes.json")}
    assert not old_seeds.intersection(c["seed"] for c in clips)
    rows=[dict(key=c["clip_id"],cid=c["clip_id"],family=c["family"],scene=c["scene_seed"],seed=c["seed"],kind=c["branch"],split="fresh",source="render",ids=list(range(8,150)),motion=str(ROOT/"physical"/c["clip_id"]/"physics/trajectory.npz")) for c in clips]
    dump(ROOT/"routes.json",rows)
    return clips

if __name__=="__main__":
    ac.HERE=ROOT
    ac.__file__=str(Path(__file__).resolve())
    if sys.argv[1]=="one":
        try: ac.collect(sys.argv[2],Path(sys.argv[3]))
        except BaseException:
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    clips=design()
    with ThreadPoolExecutor(3) as pool:list(pool.map(ac.lane,[(i,clips[i::3]) for i in range(3)]))
