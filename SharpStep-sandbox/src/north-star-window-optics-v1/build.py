"""Matched exposures on archived physical poses, with byte-level verification of the native GS8 stream."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PROJECT = RUNS.parent
SOURCE = RUNS / "north-star-preview-confirm-v1"
WALL = RUNS / "north-star-wall-clock-v1"
SCENE = RUNS / "north-star-collider-scene-dev-v1"
sys.path[:0] = [str(PROJECT / "control_gs"), str(WALL), str(SCENE)]

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from gather_launcher import load
from photon_restore import filter_rgb
from render import Renderer, to_uint8
from scene_v2 import install_renderer
from tile_noise import TileNoise

FRAMES = np.arange(30,48,dtype=np.int32)
FRACTIONS = (np.arange(24) + .5)/24 - .5
CORES = {24,25,26,27}
BRANCHES = ("positive","negative","hold")


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def worker(job):
    case, seed, outside = job
    assert os.sched_getaffinity(0) <= CORES
    cv2.setNumThreads(1)
    install_renderer()
    v = SOURCE / "cases" / case / "vision"
    with np.load(v.parent/"physics/trajectory.npz") as z:
        t = z["time_s"]
        p = z["camera_position_m"][0]
        rot = Slerp(t, Rotation.from_quat(z["camera_orientation_wxyz"][0][:,[1,2,3,0]]))
    def poses(s):
        return np.stack([np.interp(s,t,col) for col in p.T], axis=-1), rot(s).as_matrix()
    with np.load(v/"frames.npz") as z:
        origins, matrices = z["origin"], z["rotation"]
    with np.load(v/"photon-rgb.npz") as z:
        rgb = z["noisy_rgb"]
        original_enhanced = z["enhanced_rgb"]
    stage = read(v/"photon-stages.json")
    assert stage["light"]==1000 and read(v/"controller.json")["seed"]==seed
    assert len(stage["frames"])==len(rgb)==len(original_enhanced)==90
    view = Renderer.from_pose(origins[0], matrices[0], seed)
    view.call = load()
    camera = TileNoise(seed,1000,"serial",pin=False)
    data = {}
    def append(k,value):
        data.setdefault(k,[]).append(value)
    window = set(FRAMES.tolist())
    selected = [i for i in range(90) if (i not in window)==outside]
    poses_error = np.zeros(2)
    for i in selected:
        actual = stage["frames"][i]
        c = (i+.5)/30
        assert actual["frame_id"]==i and actual["exposure_ms"]==stage["plans"][str(i)]["exposure_ms"]==8
        assert sha(rgb[i])==actual["noisy_rgb_sha256"] and sha(original_enhanced[i])==actual["enhanced_rgb_sha256"]
        xyz, rotation = poses([c])
        poses_error = np.maximum(poses_error,[abs(xyz[0]-origins[i]).max(),abs(rotation[0]-matrices[i]).max()])
        assert max(poses_error)<1e-5, (case,i,poses_error)
        if not outside:
            view.paint(origins[i], matrices[i])
            depth = view.depth.copy()
            assert np.isfinite(depth).all() and np.all(depth>0)
            append("sharp",to_uint8(view.linear))
            append("depth",depth)
            append("position",origins[i].astype('f8'))
            append("rotation",matrices[i].astype('f8'))
        for ms in ((8,) if outside else (2,8)):
            subs = c + FRACTIONS*(ms/1000)
            xyz, rotations = poses(subs)
            total = np.zeros_like(view.linear, dtype=np.float64)
            sub_hashes = []
            for pos, r in zip(xyz,rotations,strict=True):
                view.paint(pos,r)
                total += view.linear
                if not outside:
                    sub_hashes.append(sha(view.linear))
            linear = total/24
            clean_sha = sha(to_uint8(linear))
            camera.prepare(i,ms)
            noisy = camera.acquire(linear,i,ms)
            if ms==8:
                assert (clean_sha==actual["integrated_rgb_sha256"] and sha(noisy)==actual["noisy_rgb_sha256"]
                        and np.array_equal(noisy,rgb[i])), (case,i,"archive radiometry")
            if not outside:
                suffix = str(ms)
                append("raw"+suffix,noisy)
                append("photon"+suffix,filter_rgb(noisy,1000,ms))
                append("clean_sha"+suffix,clean_sha)
                append("raw_sha"+suffix,sha(noisy))
                append("sub_sha"+suffix,sub_hashes)
                append("sub_s"+suffix,subs)
                append("sub_position"+suffix,xyz)
                append("sub_rotation"+suffix,rotations)
    camera.close()
    if not outside:
        arrays = {k:np.stack(value) for k,value in data.items()}
        arrays.update(frame_id=FRAMES,center_s=(FRAMES+.5)/30,sub_weights=np.full(24,1./24),scene_seed=np.int64(seed))
        dest = HERE/"cases"/(case+".npz")
        with dest.with_suffix(".tmp").open("wb") as handle:
            np.savez(handle,**arrays)
        dest.with_suffix(".tmp").replace(dest)
    print("outside" if outside else "pack",case,len(selected),flush=True)
    return {"case":case,"matching_raw8":len(selected),"matching_clean8":len(selected),
            "max_center_origin_error_m":float(poses_error[0]),"max_center_rotation_element_error":float(poses_error[1])}


def main():
    subprocess.run(["sha256sum","--quiet","-c","registration.sha256"], cwd=HERE, check=True)
    assert os.sched_getaffinity(0)==CORES
    design = read(SOURCE/"design.json")
    cases = [(g["clip_id"]+"-"+b,g["scene_seed"]) for g in design["clips"] for b in BRANCHES]
    assert len(cases)==36
    with ProcessPoolExecutor(max_workers=4) as pool:
        packed = list(pool.map(worker,[(name,seed,False) for name,seed in cases]))
        print("all 36 windows published",flush=True)
        remaining = list(pool.map(worker,[(name,seed,True) for name,seed in cases]))
    for group in design["clips"]:
        names = [HERE/"cases"/(group["clip_id"]+"-"+b+".npz") for b in BRANCHES]
        with np.load(names[0]) as ref:
            for peer in names[1:]:
                with np.load(peer) as alt:
                    for field in ("position","rotation","sharp","depth","raw2","raw8","photon2","photon8","sub_sha2","sub_sha8"):
                        np.testing.assert_array_equal(ref[field][:6],alt[field][:6])
    write(HERE/"audit.json",dict(physical_cases=36,independent_initializations=12,window_frames=648,window_exposures=1296,
          window_unique_samples=31104,all_native_integrations_and_noise_exact=3240,all_original_raw_and_enhanced_hashes=6480,
          common_prefix_triplets=12,window=packed,rest_of_native_stream=remaining))


if __name__=="__main__":
    main()
