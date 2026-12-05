"""Render the common ten GS8 observations after each candidate acquisition."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from fork_capture import BRANCHES,OFFSETS,Renderer,SpatialIntegrator,exposure,families,motion,path_query,save_npz

TIMES=.05+np.arange(10)/30

def capture_family(job):
    split,key,group=job
    for branch in BRANCHES:
        dst=HERE/"optics"/split/key/(branch+".npz")
        if dst.is_file():
            continue
        directory,spec=group[branch]
        data=motion.load_streams(directory/"physics/trajectory.npz",0)
        b=spec["packet"]["apply_sim_s"]
        query=path_query(data)
        origin,orient=query(b+OFFSETS[:1])
        camera=Renderer.from_pose(origin[0],orient[0],spec["scene_seed"],True)
        renderer=SpatialIntegrator(camera,2)
        local=(data["camera_position_m"]-camera.origin)@camera.basis
        req=(data["time_s"]>=b-.025)&(data["time_s"]<=b+.36)
        assert np.all(local[req]>=camera.bounds[:3]+.01) and np.all(local[req]<=camera.bounds[3:]-.01)
        for box in camera.boxes:
            assert np.all(np.any((local[req]<box[:3]-.01)|(local[req]>box[3:]+.01),axis=1))
        observed=[exposure(renderer,camera,query,b+dt) for dt in TIMES]
        save_npz(dst,{k:np.stack([v[k] for v in observed]) for k in ("raw","xyz","rot","depth")})
    print("captured",split,key,flush=True)


if __name__=="__main__":
    split=sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(capture_family,[(split,k,g) for k,g in families(split).items()]))
