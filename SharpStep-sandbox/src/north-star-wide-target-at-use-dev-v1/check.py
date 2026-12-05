"""Independent pinhole rays at native actuator ticks. No renderer or interpolated poses."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
LIVE = RUNS / "north-star-wide-adc-phase-live-dev-v1"


def read(path):
    return json.loads(path.read_text())


def visible_x(position, rotation, boxes, room, focal):
    corners = np.array(list(itertools.product(*zip(boxes[0,0], boxes[0,1]))))
    local = (corners - position) @ rotation
    assert np.all(local[:,0] > 0)
    center = np.array([191.5,107.5])
    projection = center - focal*local[:,1:]/local[:,0,None]
    lo = np.maximum(np.floor(projection.min(0)).astype(int)-1, 0)
    hi = np.minimum(np.ceil(projection.max(0)).astype(int)+1, [383,215])
    u,v = np.meshgrid(np.arange(lo[0],hi[0]+1), np.arange(lo[1],hi[1]+1))
    rays = np.stack([np.ones_like(u),(center[0]-u)/focal,(center[1]-v)/focal],axis=-1) @ rotation.T
    with np.errstate(divide="ignore",invalid="raise"):
        limits = (room-position)[:,None,None,:]/rays
        wall = np.max(limits,axis=0).min(-1)
        entries = []
        for box in boxes:
            limits = (box-position)[:,None,None,:]/rays
            first, last = limits.min(0).max(-1), limits.max(0).min(-1)
            entries.append(np.where((first>0) & (first<=last) & (first<wall),first,np.inf))
    nearest = np.min(entries,axis=0)
    observed = u[(entries[0] == nearest) & np.isfinite(nearest)]
    return len(observed), float(observed.mean()) if observed.size else None


def main():
    result = read(HERE / "results.json")
    design = read(LIVE / "design.json")
    scene = read(RUNS / "north-star-collider-scene-dev-v1/design.json")["scene"]
    room = np.array([scene["bounds_min_m"],scene["bounds_max_m"]])
    boxes = np.array([[o["min_m"],o["max_m"]] for o in scene["objects"]])
    half = np.array(design["size"]) / 2
    checked, missing = 0, 0
    for row in result["rows"]:
        path = LIVE / "cases" / row["case"]
        acts = read(path / "events.json")["acts"]
        with np.load(path / "physics/trajectory.npz") as z:
            t,q,p = z["time_s"],z["camera_orientation_wxyz"][0],z["camera_position_m"][0]
        with np.load(path / "physical-target.npz") as z:
            mt,m = z["time_s"],z["measured_xyz"]
        for rec in row["cohort"]:
            if rec["applied_sim_s"] is None:
                assert rec["error"]["use"] is None
                missing += 1
                continue
            a = acts[round(50*rec["applied_sim_s"])]
            assert a["selected"] == rec["frame"]
            k = round(200*a["sim"])
            assert abs(t[k]-a["sim"]) < 1e-10 and abs(mt[k+1]-t[k]) < 1e-10
            boxes[0] = [m[k+1]-half,m[k+1]+half]
            rot = Rotation.from_quat(q[k,[1,2,3,0]]).as_matrix()
            n,x = visible_x(p[k],rot,boxes,room,design["wide_fx_px"])
            value = abs(a["marker"][0]-x) if a["marker"] and n>=25 else None
            assert value == rec["error"]["use"]
            checked += 1
    (HERE / "verification.json").write_text(json.dumps(dict(cases=len(result["rows"]),
        actual_frame_uses_checked_by_numpy_rays=checked,missing_motor_receipts=missing),indent=2)+"\n")


if __name__ == "__main__":
    main()
