"""Render all registered exposures and camera history using the original CPU optics."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT/"control_gs"))
from render import Renderer, to_uint8, quadrature, save_npz, write_json


def capture(c):
    key = c["clip_id"]
    output = HERE/"frames"/f"{key}.npz"
    if output.exists():
        return
    ids = np.asarray(json.loads((HERE/"design.json").read_text())["frame_ids"])
    all_ids = np.sort(np.r_[ids,ids-1])
    camera = Renderer(HERE/"motion"/f"{key}.npz",c["scene_seed"],True)
    pos, rot = camera.poses(camera.centers[all_ids])
    ts, weights = quadrature(camera.centers[all_ids],20,48)
    rgb, noisy, targets = [], [], []
    for j,i in enumerate(all_ids):
        camera.paint(pos[j],rot[j])
        targets.append(to_uint8(camera.linear.astype("f8")))
        xyz, ori = camera.poses(ts[j])
        acc = np.zeros_like(camera.linear,dtype="f8")
        for t,r,w in zip(xyz,ori,weights):
            camera.paint(t,r)
            acc += np.multiply(camera.linear,w,dtype=np.float64)
        rgb.append(to_uint8(acc))
        rng = np.random.default_rng([921122,c["seed"],int(i)])
        photons = rng.poisson(2500*acc)
        noisy.append(to_uint8((photons+rng.normal(0,3,photons.shape))/2500))
    local = (camera.position-camera.origin) @ camera.basis
    clearance = []
    for b in camera.boxes:
        gap = np.maximum(b[:3]-local,local-b[3:])
        # Euclidean exterior distance or penetration into nearest face.
        distance = np.linalg.norm(gap.clip(min=0),axis=1)+np.minimum(np.max(gap,axis=1),0)
        clearance.append(float(distance.min()))
    depth_bad = np.any(local<camera.bounds[:3],axis=1) | np.any(local>camera.bounds[3:],axis=1)
    write_json(HERE/"geometry"/f"{key}.json",dict(min_clearance_m=clearance,outside_room_ticks=int(depth_bad.sum()),
               id=key,scene=camera.scene))
    save_npz(output,dict(frame_id=all_ids,raw=np.stack(rgb),raw_noisy=np.stack(noisy),sharp=np.stack(targets)))
    print("captured",key,flush=True)


if __name__ == "__main__":
    specs = json.loads((HERE/"design.json").read_text())["clips"]
    if len(sys.argv)>1:
        specs=[c for c in specs if c["clip_id"] in sys.argv[1:]]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(capture,specs))
