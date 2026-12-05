"""Compute the first linear optical integral from native truth, then redraw the camera noise."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parents[1]/"control_gs"),str(ROOT.parent/"north-star-wall-clock-v1")]
from render import Renderer, to_uint8
from tile_noise import TileNoise

design=json.loads((ROOT/"design.json").read_text())
result={}
for clip,mode,arm in design["order"]:
    name=f"{clip}-{mode}-{arm}"; case=ROOT/"cases"/name
    spec=next(v for v in design["clips"] if v["clip_id"]==clip)
    stage=json.loads((case/"vision/photon-stages.json").read_text())["frames"][0]
    ms=stage["exposure_ms"];seed=spec["scene_seed"];c=.5/30
    tt=c+((np.arange(24)+.5)/24-.5)*ms/1000
    with np.load(case/"physics/trajectory.npz") as f:
        t=f["time_s"];p=f["camera_position_m"][0];q=f["camera_orientation_wxyz"][0][:,[1,2,3,0]]
        u=np.r_[tt,c]; pos=np.stack([np.interp(u,t,v) for v in p.T],axis=-1);rot=Slerp(t,Rotation.from_quat(q))(u).as_matrix()
    view=Renderer.from_pose(pos[-1],rot[-1],seed,True)
    total=np.zeros_like(view.linear,dtype=np.float64)
    for pp,rr in zip(pos[:-1],rot[:-1]):
        view.paint(pp,rr);total+=view.linear
    linear=total/24
    digest=lambda v:hashlib.sha256(v.tobytes()).hexdigest()
    camera=TileNoise(seed,1000,"serial",pin=False)
    camera.prepare(0,ms);raw=camera.acquire(linear,0,ms);camera.close()
    got_integral=digest(to_uint8(linear));got_raw=digest(raw)
    result[name]=dict(exposure_ms=ms,optical_sha256=got_integral,optical_ok=got_integral==stage["integrated_rgb_sha256"],noisy_sha256=got_raw,noisy_ok=got_raw==stage["noisy_rgb_sha256"])
(ROOT/"replayed-first-optics.json").write_text(json.dumps(result,indent=2)+"\n")
print("optical",sum(v["optical_ok"] for v in result.values()),"raw",sum(v["noisy_ok"] for v in result.values()),"of",len(result))
