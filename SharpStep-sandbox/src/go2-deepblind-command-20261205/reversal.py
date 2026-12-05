"""Prospective independent replication cohort with signed steering reversals and braking."""
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from pathlib import Path
import numpy as np
from envrun import ROOT,OLD
import acquisition as ac
from data import dump,read
import build_fresh

DEST=ROOT/"reversal"
def design():
    DEST.mkdir(exist_ok=True)
    spec=read(ROOT/"design.json")
    rng=np.random.default_rng(128808)
    used={r["seed"] for f in (ROOT/"routes.json",OLD/"routes.json") for r in read(f)}
    clips=[]
    for i,world in enumerate(rng.choice(np.arange(684000000,684900000),12,replace=False)):
        family=f"reverse-{i:02d}"
        assert world not in used
        sign=(-1)**i
        yaw=float(rng.uniform(.78,1.12))*sign
        vx=float(rng.uniform(.30,.48));vy=float(rng.uniform(.04,.14))*sign
        onset=1.6+.04*(i%4);end=round(onset+.8,2)
        pose=dict(zip(("x","y","yaw"),map(float,rng.uniform([-.25,-.25,-.3],[.25,.25,.3]))))
        for kind,ang in (("hold",yaw),("reverse",-yaw)):
            clip=dict(spec["clips"][0])
            clip.update(clip_id=family+"-"+kind,family=family,split="reversal",seed=int(world),scene_seed=int(world)+1000000,
                        surface=("flat","wave","uneven")[i%3],profile=kind,branch=kind,initial_pose=pose,
                        command_waypoints=[[-2,0,0,0],[.32,0,0,0],[.74,vx,vy,yaw],[3.1,vx,vy,yaw],
                        [3.26,-.45*vx,-vy,-yaw],[3.7,-.45*vx,-vy,-yaw],[4.12,0,0,0],[5,0,0,0]],
                        packet=dict(plan_id=0,issued_sim_s=round(onset-.06,2),apply_sim_s=round(onset,2),end_sim_s=end,yaw_rad_s=ang))
            clips.append(clip)
    spec.update(master_seed=128808,clips=clips)
    p=DEST/"design.json"
    if p.exists():assert read(p)==spec
    else:dump(p,spec)
    rows=[dict(key=c["clip_id"],cid=c["clip_id"],family=c["family"],scene=c["scene_seed"],seed=c["seed"],kind=c["branch"],split="reversal",source="render",ids=list(range(8,150)),motion=str(DEST/"physical"/c["clip_id"]/"physics/trajectory.npz")) for c in clips]
    dump(DEST/"routes.json",rows)
    return clips,rows

def continuous_capture(key,output):
    import importlib.util
    from unittest.mock import patch
    native_spec=importlib.util.spec_from_file_location("go2_reverse_recording",ac.SOURCE)
    native=importlib.util.module_from_spec(native_spec)
    native_spec.loader.exec_module(native)
    native.ROOT=DEST
    import motions_isaac
    original=motions_isaac.collect
    def collect(args,rec):
        from isaaclab_tasks.manager_based.locomotion.velocity.config.go2 import rough_env_cfg
        class Continuous(rough_env_cfg.UnitreeGo2RoughEnvCfg_PLAY):
            def __post_init__(self):
                super().__post_init__()
                self.terminations.base_contact=None
        with patch.object(rough_env_cfg,"UnitreeGo2RoughEnvCfg_PLAY",Continuous):
            return original(args,rec)
    with patch.object(motions_isaac,"collect",collect):
        native.run(key,output)

if __name__=="__main__":
    ac.HERE=DEST;ac.__file__=str(Path(__file__).resolve())
    if sys.argv[1]=="one":
        try:continuous_capture(sys.argv[2],Path(sys.argv[3]))
        except BaseException:
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    clips,rows=design()
    with ThreadPoolExecutor(3) as pool:list(pool.map(ac.lane,[(i,clips[i::3]) for i in range(3)]))
    build_fresh.ROOT=DEST
    with ProcessPoolExecutor(4) as pool:list(pool.map(build_fresh.build_family,[rows[i:i+2] for i in range(0,len(rows),2)]))
