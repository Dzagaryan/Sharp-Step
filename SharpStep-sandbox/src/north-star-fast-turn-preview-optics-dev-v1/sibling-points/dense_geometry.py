"""Count all initially visible near rays which remain physically visible in each action branch."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OP = HERE.parent
sys.path.insert(0, str(OP))
from imaging import geometry, PHYS, read


def support(clip):
    folder=OP/"images"/clip["clip_id"]
    depth=np.load(folder/"depth.npy", mmap_mode="r")[48:60]
    _,_,origins,rot,_=geometry(PHYS,clip)
    origins,rot=origins[48:60],rot[48:60]
    yy,xx=np.mgrid[9:207,9:375]
    eligible=depth[0,yy,xx]<=1.
    u,v=xx[eligible],yy[eligible]
    z=depth[0,v,u]
    p0=np.column_stack((np.ones(len(u)), (191.5-u)/276., (107.5-v)/276.))*z[:,None]
    world=origins[0]+p0@rot[0].T
    mask=np.ones(len(z),bool)
    for k in range(12):
        local=(world-origins[k])@rot[k]
        xy=np.array([191.5,107.5])-276.*local[:,1:]/local[:,:1].clip(.1)
        px,py=np.rint(xy).astype(int).T
        valid=(px>=8)&(px<376)&(py>=8)&(py<208)&(local[:,0]>.1)
        actual=depth[k,py.clip(0,215),px.clip(0,383)]
        mask &=valid & (abs(local[:,0]-actual)<=.035+.03*local[:,0])
    return v*384+u,mask


def compute():
    group={}
    for c in read(PHYS/"design.json")["clips"]:
        group.setdefault(c["family"],{})[c["branch"]]=support(c)
    result={}
    for name,arms in group.items():
        start=arms["keep"][0]
        for ids,_ in arms.values():
            np.testing.assert_array_equal(ids,start)
        mask=np.logical_and.reduce([m for _,m in arms.values()])
        result[name]={"initial_near_pixels":int(start.size),"visible_all_12_by_branch":{k:int(m.sum()) for k,(_,m) in arms.items()},
                      "visible_all_12_in_all_three_branches":int(mask.sum()),
                      "fraction_of_initial_near_rays":float(mask.mean()) if mask.size else None}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(compute(),indent=2)+"\n")
