"""Can any fixed near point stay in view on all three camera paths, ignoring walls?"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from imaging import geometry, PHYS, read


def intersect(paths, near_everywhere):
    normals=[]
    limits=[]
    for origins, rotations in paths:
        for k,(c,r) in enumerate(zip(origins,rotations)):
            edge=9 if k==0 else 8
            halfwidth=(191.5-edge)/276.
            halfheight=(107.5-edge)/276.
            planes=[([-halfwidth,1,0],0),([-halfwidth,-1,0],0),([-halfheight,0,1],0),
                    ([-halfheight,0,-1],0),([-1,0,0],-.1)]
            if k==0 or near_everywhere:planes.append(([1,0,0],1.))
            for local,distance in planes:
                normal=r@local
                normals.append(normal)
                limits.append(distance+normal@c)
    normals=np.asarray(normals)
    a=np.column_stack((normals,np.linalg.norm(normals,axis=1)))
    result=linprog([0,0,0,-1],A_ub=a,b_ub=limits,bounds=[(None,None)]*3+[(0,None)],method="highs")
    if result.status==2:return {"feasible":False}
    if not result.success:raise RuntimeError(result.message)
    point,radius=result.x[:3],result.x[3]
    # Independently check projections at 6 axis extrema of proposed ball for every pose.
    offsets=np.r_[np.eye(3),-np.eye(3),np.zeros((1,3))]*radius
    for origins,rotations in paths:
        for k,(origin,r) in enumerate(zip(origins,rotations)):
            q=(point+offsets-origin)@r
            uv=np.array([191.5,107.5])-276*q[:,1:]/q[:,:1]
            edge=9 if k==0 else 8
            assert np.all(uv>=edge-1e-5) and np.all(uv<=[383-edge+1e-5,215-edge+1e-5])
            assert np.min(q[:,0])>=.1-1e-8
            if k==0 or near_everywhere:assert np.max(q[:,0])<=1.+1e-8
    return {"feasible":True,"world_center_m":point.tolist(),"inside_radius_m":float(radius)}


def main():
    families={}
    for c in read(PHYS/"design.json")["clips"]:
        _,_,p,r,_=geometry(PHYS,c)
        families.setdefault(c["family"],[]).append((p[48:60],r[48:60]))
    return {k:{"near_at_initial":intersect(v,False),"near_at_every_center":intersect(v,True)} for k,v in families.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(main(),indent=2)+"\n")
