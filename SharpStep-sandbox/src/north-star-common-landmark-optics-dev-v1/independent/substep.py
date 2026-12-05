import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from measure import HERE, BRANCHES, read
from noise_observer import classify, geometry, PHYS, kernel, render


def samples(model, track, pose, times):
    t = track["time_s"]
    pos = track["camera_position_m"][0].astype("f8")
    quat = track["camera_orientation_wxyz"][0, :, [1,2,3,0]].T
    world = Rotation.from_quat(quat)
    p, r = pose(times)
    if model == "hold":
        ix = np.searchsorted(t, times, side="right")-1
        return pos[ix], world[ix].as_matrix()
    k = np.flatnonzero(np.isclose(t,1.620,atol=1e-12,rtol=0)).item()
    select = (times >= t[k]) & (times <= t[k+1])
    if not select.any():
        return p, r
    zero = world[k]
    rotations = (zero.inv()*world[k-1:k+3]).as_rotvec()
    for values, array in ((pos[k-1:k+3], p),(rotations, r)):
        tangents=[(values[1]-values[0])/(t[k]-t[k-1]),(values[3]-values[2])/(t[k+2]-t[k+1])]
        fit=CubicHermiteSpline(t[k:k+2], values[1:3], tangents)
        np.testing.assert_allclose(fit(t[k:k+2]),values[1:3],atol=1e-12,rtol=0)
        interp=fit(times[select])
        array[select] = interp if array is p else (zero*Rotation.from_rotvec(interp)).as_matrix()
    return p,r


def main(dest):
    design = read(PHYS/"design.json")["clips"]
    original = read(HERE/"noise.json")
    out = {}
    for index, family in enumerate(sorted(original)):
        out[family]={}
        paths = [next(s for s in design if s["clip_id"] == f"{family}-{b}") for b in BRANCHES]
        tracks=[]
        for spec in paths:
            fn=PHYS/"physical"/spec["clip_id"]/"physics/trajectory.npz"
            with np.load(fn) as a:
                z={k:a[k] for k in ("time_s","camera_position_m","camera_orientation_wxyz")}
            tracks.append((geometry(PHYS,spec),z))
        for ms in (8,20):
            out[family][ms] = {"linear":original[family][str(ms)]}
            for model in ("hold","hermite"):
                templates = []
                for (pose, centers, _, _, view),z in tracks:
                    times,_ = render.quadrature(centers[48:49],ms,48)
                    p,r=samples(model,z,pose,times[0])
                    templates.append(kernel(view,p,r))
                out[family][ms][model] = classify(np.stack(templates),ms,index)
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE/"substep.json")
    main(parser.parse_args().output)
