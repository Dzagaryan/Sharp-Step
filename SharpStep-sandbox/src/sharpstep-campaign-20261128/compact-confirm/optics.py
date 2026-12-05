"""Render preassigned common full-resolution noisy observations as each native outcome arrives."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import os
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"image-noise-confirm"))
import capture_area as area
from render import Renderer,quadrature,save_npz,to_uint8,write_json

CORES=(8,9,11,13,15,18)
DESIGN=json.loads((HERE/"design.json").read_text())


def render(job):
    spec,core=job
    os.sched_setaffinity(0,{core})
    key=spec["clip_id"]
    output=HERE/"frames"/(key+".npz")
    if output.is_file():
        return
    outcome=HERE/"outcomes"/(key+".json")
    while not outcome.is_file():
        time.sleep(2)
    report=json.loads(outcome.read_text())
    ids=np.asarray(report["eligible_frames"],dtype=int)
    if not len(ids):
        return
    assert all(i in DESIGN["frame_ids"] for i in ids)
    cam=Renderer(HERE/"motion"/(key+".npz"),spec["scene_seed"],True)
    area.HERE=HERE
    area.correct(cam,key)
    integrator=area.SpatialIntegrator(cam,2)
    pos,ori=cam.poses(cam.centers[ids])
    ts,weights=quadrature(cam.centers[ids],20,48)
    images={k:[] for k in ("sharp","raw","noisy")}
    for i,p,r,times in zip(ids,pos,ori,ts):
        target,raw=area.radiance(integrator,(p,r),cam.poses(times),weights)
        rng=np.random.default_rng([33005703,spec["seed"],int(i)])
        noisy=(rng.poisson(2500*raw)+rng.normal(0,3,raw.shape))/2500
        for k,v in (("sharp",target),("raw",raw),("noisy",noisy)):
            images[k].append(to_uint8(v))
    save_npz(output,dict(frame_id=ids,**{k:np.stack(v) for k,v in images.items()}))
    print("rendered",key,flush=True)


if __name__=="__main__":
    limit=int(sys.argv[1])
    assert limit in DESIGN["looks"]
    if limit!=90:
        previous={300:90,810:300}[limit]
        assert json.loads((HERE/f"look-{previous}.json").read_text())["next"]==limit
    with ProcessPoolExecutor(len(CORES)) as pool:
        list(pool.map(render,[(s,CORES[n%len(CORES)]) for n,s in enumerate(DESIGN["clips"][:limit])]))
