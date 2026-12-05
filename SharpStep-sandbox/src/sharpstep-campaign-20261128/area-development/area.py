"""Construct matched pixel-aperture TRAIN and VAL observations from archived native Go2 motion."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
CORPUS=HERE.parents[1]/"go2-gs-corpus-v1"
sys.path.insert(0,str(HERE.parent/"image-noise-confirm"))
import capture_area as optics
from render import save_npz, write_json, to_uint8, quadrature, Renderer

IDS=np.arange(7,150,15)
design=json.loads((CORPUS/"design.json").read_text())
SPECS=[s for s in design["clips"] if s["split"] in ("train","validation")]


def generate(spec):
    key=spec["clip_id"]
    output=HERE/"frames"/(key+".npz")
    if output.is_file():
        return
    path=CORPUS/"motion"/(key+".npz")
    camera=Renderer(path,spec["scene_seed"],True)
    optics.HERE=HERE
    optics.correct(camera,key)
    integrator=optics.SpatialIntegrator(camera,2)
    t=camera.centers[IDS]
    xyz,rot=camera.poses(t)
    ts,weights=quadrature(t,20,48)
    bank={k:[] for k in ("raw","noisy","sharp")}
    for f,x,r,sample in zip(IDS,xyz,rot,ts):
        target,raw=optics.radiance(integrator,(x,r),camera.poses(sample),weights)
        rng=np.random.default_rng([9015717,spec["seed"],int(f)])
        noisy=(rng.poisson(2500*raw)+rng.normal(0,3,raw.shape))/2500
        for name,img in (("raw",raw),("noisy",noisy),("sharp",target)):
            bank[name].append(to_uint8(img))
    write_json(HERE/"provenance"/(key+".json"),dict(clip=key,scene=spec["scene_seed"],seed=spec["seed"],
               split=spec["split"],frame_id=IDS.tolist(),motion_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save_npz(output,dict(frame_id=IDS,**{k:np.stack(v) for k,v in bank.items()}))
    print("rendered",spec["split"],key,flush=True)


if __name__=="__main__":
    assert len(SPECS)==50 and len(IDS)==10
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(generate,SPECS))
