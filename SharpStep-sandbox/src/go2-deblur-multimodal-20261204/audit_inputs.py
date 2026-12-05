"""Audit camera clearance, paired starts and pixel integration before scoring."""
import sys
import numpy as np
from data import HERE, RUNS, STORE, read, dump, noisy, native_packet
sys.path.insert(0,str(RUNS/"north-star-fast-turn-preview-optics-dev-v1"))
import imaging
from geometry import author,gyro_maps
from models import field
import torch

def audit():
    rows=[r for r in read(HERE/"routes.json") if r["split"] in ("validation","test")]
    evidence=[]; prefixes={}
    for r in rows:
        key=r["key"];d=STORE/key;fids=r["ids"];ids=np.asarray(fids)
        raw=np.load(d/"raw.npy",mmap_mode="r"); sharp=np.load(d/"sharp.npy",mmap_mode="r")
        pose,centers,p,rot,view=imaging.geometry(HERE,{"clip_id":key,"scene_seed":r["scene"]})
        times,weights=imaging.render.quadrature(centers[ids],20,48)
        world=pose(times.ravel())[0]
        local=(world-view.origin)@view.basis
        b=view.boxes
        distance=np.maximum(np.maximum(b[None,:,:3]-local[:,None],local[:,None]-b[None,:,3:]),0)
        box_min=np.linalg.norm(distance,axis=2).min(axis=1)
        wall_min=np.minimum(local-view.bounds[:3],view.bounds[3:]-local).min(axis=1)
        event=native_packet(r); upto=np.flatnonzero(centers[ids]+.010<event["sim_s"])
        family=r["family"]
        if family in prefixes:
            identical=np.mean(raw[upto]==prefixes.pop(family))
        else:
            prefixes[family]=raw[upto].copy();identical=None
        checked=False
        if key in ("new-01-walk","new-08-turn"):
            j=9;i=ids[j];view.paint(p[i],rot[i])
            np.testing.assert_array_equal(sharp[j],imaging.render.to_uint8(view.linear))
            positions,rotations=pose(times[j])
            slow=imaging.reference(view,positions,rotations)
            np.testing.assert_array_equal(slow,imaging.kernel(view,positions,rotations))
            np.testing.assert_array_equal(noisy(slow,r["scene"],int(i)),raw[j])
            with np.load(d/"features.npz") as file:rates=file["gyro11"][j]
            expected=author.motion_field(np.linspace(0,.02,11),rates[:,[1,2,0]]*[-1.,-1.,1.])
            actual=field(torch.from_numpy(gyro_maps(rates[None])),torch.zeros(1,2),216,384,2)[0].permute(1,2,0).numpy()
            np.testing.assert_allclose(actual,expected,rtol=0,atol=.0002);checked=True
        evidence.append(dict(key=key,min_box_m=float(box_min.min()),min_wall_m=float(wall_min.min()),
                             frames_crossing_solid=int(np.sum(((box_min<=0)|(wall_min<=0)).reshape(len(ids),48).any(axis=1))),
                             prefix_equal_fraction=identical,reference_render_checked=checked))
    dump(HERE/"input-audit.json",evidence)
    print([(a['key'],a['frames_crossing_solid']) for a in evidence if a['frames_crossing_solid']])
if __name__=="__main__":audit()
