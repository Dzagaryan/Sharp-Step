"""Render the same prior view and three candidate GS8 exposures on each native fork."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/"tracker-calibration"),str(HERE.parent/"fast-imu")]
from aperture_capture import SpatialIntegrator
import motion
from render import Renderer, quadrature, save_npz, write_json

SOURCES = {"train": (motion.DEV, motion.TEST), "test": (HERE.parent/"forecast-confirm",)}
OFFSETS = np.array([-.016666666666666666,.006,.016,.026])
BRANCHES = ("keep","zero","reverse")


def families(split):
    groups = defaultdict(dict)
    for source in SOURCES[split]:
        for spec in motion.read(source/"design.json")["clips"]:
            root = source/"physical"/spec["clip_id"]
            groups[spec["family"]][spec["branch"]] = (root,spec)
    assert len(groups) == {"train":12,"test":18}[split]
    assert all(set(a) == set(BRANCHES) for a in groups.values())
    return groups


def path_query(data):
    t,xyz,q = [data[k] for k in ("time_s","camera_position_m","camera_orientation_wxyz")]
    rot = Slerp(t, Rotation.from_quat(q[:,[1,2,3,0]]))
    def query(ts):
        return np.column_stack([np.interp(ts,t,c) for c in xyz.T]), rot(ts).as_matrix()
    return query


def exposure(renderer, cam, query, center):
    p, r = query(np.array([center]))
    sharp = renderer.frame(p[0],r[0]).astype("f4")
    cam.paint(p[0],r[0])
    depth = cam.depth.copy()
    ts, weights = quadrature(np.array([center]),8,48)
    path, orientation = query(ts[0])
    raw = np.zeros_like(sharp,dtype="f8")
    for x, o, w in zip(path,orientation,weights):
        raw += renderer.frame(x,o)*w
    return dict(raw=raw.astype("f4"),sharp=sharp,depth=depth,xyz=p[0],rot=r[0])


def capture(job):
    split, fam, group = job
    path = HERE/"optics"/split/(fam+".npz")
    if path.is_file():
        return
    seen, fields, sources = [], defaultdict(list), {}
    seed = group["keep"][1]["scene_seed"]
    for branch in BRANCHES:
        directory, spec = group[branch]
        assert seed == spec["scene_seed"]
        data = motion.load_streams(directory/"physics/trajectory.npz",0)
        receipt = motion.packet(directory)
        b = receipt["packet"]["apply_sim_s"]
        assert receipt["sim_s"] <= b-.005
        past = data["time_s"] <= b-.005+1e-12
        if seen:
            for k in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n"):
                np.testing.assert_array_equal(data[k][past],seen[0][k][past])
        seen.append(data)
        query = path_query(data)
        xyz,rot = query(b+OFFSETS[:1])
        if branch == BRANCHES[0]:
            cam=Renderer.from_pose(xyz[0],rot[0],seed,True)
            renderer=SpatialIntegrator(cam,2)
            base=exposure(renderer,cam,query,b+OFFSETS[0])
            for k,v in base.items():
                fields["prior_"+k]=v
        else:
            np.testing.assert_array_equal(xyz[0],fields["prior_xyz"])
            np.testing.assert_array_equal(rot[0],fields["prior_rot"])
        local=(data["camera_position_m"]-cam.origin)@cam.basis
        required=(data["time_s"]>=b-.025)&(data["time_s"]<=b+.035)
        assert np.all(local[required]>cam.bounds[:3]+.01) and np.all(local[required]<cam.bounds[3:]-.01)
        for box in cam.boxes:
            assert np.all(np.any((local[required]<box[:3]-.01)|(local[required]>box[3:]+.01),axis=1))
        current=[exposure(renderer,cam,query,b+dt) for dt in OFFSETS[1:]]
        for k in current[0]:
            fields[k].append(np.stack([v[k] for v in current]))
        sources[branch] = dict(clip=spec["clip_id"],cut_s=b-.005,receipt_s=receipt["sim_s"],apply_s=b,
                   sha256=hashlib.sha256((directory/"physics/trajectory.npz").read_bytes()).hexdigest())
    write_json(path.with_suffix(".json"),dict(scene=cam.scene,sources=sources,order=BRANCHES,centers_from_b=OFFSETS.tolist()))
    save_npz(path,{k:np.asarray(v) for k,v in fields.items()})
    print("captured",split,fam,flush=True)


if __name__ == "__main__":
    split=sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(capture,[(split,fam,group) for fam,group in families(split).items()]))
