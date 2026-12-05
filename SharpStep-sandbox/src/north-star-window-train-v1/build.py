"""Capture both GS shutters on registered TRAIN windows and compare against the preceding photon archive."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
STAND = RUNS.parent
CORPUS = RUNS / "go2-gs-corpus-v1"
HISTORY = RUNS / "north-star-preview-finetune-v1"
sys.path[:0] = [str(STAND/"control_gs"),str(STAND/"restoration"),str(RUNS/"north-star-wall-clock-v1"),
                str(RUNS/"north-star-collider-scene-dev-v1")]
import cv2
import numpy as np
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints
from gather_launcher import load
from photon_restore import filter_rgb
from render import Renderer, quadrature, to_uint8
from scene_v2 import textures
from tile_noise import TileNoise

def sha(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def read(path):
    return json.loads(path.read_text())


def worker(route):
    assert os.sched_getaffinity(0)<={24,25,26,27}
    cv2.setNumThreads(1)
    name = route["clip"]
    ids = np.asarray(route["frame_id"],dtype="i4")
    seed = route["scene_seed"]
    view = Renderer(CORPUS/"motion"/(name+".npz"),seed,True)
    assert view.scene==read(CORPUS/"scenes"/(name+".json"))
    view.call = load()
    view.atlas = textures(seed)
    with np.load(HISTORY/"train-captures"/(name+".npz")) as f:
        old_frame_ids = f["frame_id"]
        overlap = np.flatnonzero(np.isin(old_frame_ids, np.arange(route["overlap_start"],route["overlap_start"]+5)))
        assert len(overlap)==5
        old = {int(i):(int(ms),sharp,raw) for i,ms,sharp,raw in zip(old_frame_ids[overlap],f["shutter_ms"][overlap],
            f["sharp_rgb"][overlap],f["noisy_rgb"][overlap],strict=True)}
    with np.load(CORPUS/"frames"/(name+".npz")) as f:
        original_depth = f["depth_z_m"][ids]
        original_ids = f["object_id"][ids]
    center = view.centers[ids]
    np.testing.assert_array_equal(center,route["center_s"])
    positions,rotations = view.poses(center)
    data = {}
    def append(k,a):
        data.setdefault(k,[]).append(a)
    noise = TileNoise(seed,1000,"serial",pin=False)
    try:
        for offset,(i,c) in enumerate(zip(ids,center,strict=True)):
            view.paint(positions[offset],rotations[offset])
            sharp = to_uint8(view.linear.astype("f8"))
            append("sharp",sharp)
            np.testing.assert_array_equal(view.depth,original_depth[offset])
            np.testing.assert_array_equal(view.ids,original_ids[offset])
            assert np.isfinite(view.depth).all() and np.all(view.depth>0)
            append("depth",view.depth.copy())
            if i in old:
                np.testing.assert_array_equal(sharp,old[i][1])
            for ms in (2,8):
                key = str(ms)
                times,weights = quadrature(np.asarray([c]),ms,24)
                np.testing.assert_array_equal(weights,np.full(24,1/24))
                xyz,rotation = view.poses(times[0])
                total = np.zeros_like(view.linear,dtype=np.float64)
                sub_sha = []
                for p,r in zip(xyz,rotation,strict=True):
                    view.paint(p,r)
                    total += view.linear
                    sub_sha.append(sha(view.linear))
                linear = total/24
                noise.prepare(int(i),ms)
                raw = noise.acquire(linear,int(i),ms)
                if i in old and old[i][0]==ms:
                    np.testing.assert_array_equal(raw,old[i][2])
                append("raw"+key,raw)
                append("photon"+key,filter_rgb(raw,1000,ms))
                append("clean_sha"+key,sha(to_uint8(linear)))
                append("raw_sha"+key,sha(raw))
                append("sub_s"+key,times[0])
                append("sub_sha"+key,sub_sha)
                append("sub_position"+key,xyz)
                append("sub_rotation"+key,rotation)
    finally:
        noise.close()
    arrays = {k:np.stack(value) for k,value in data.items()}
    arrays.update(frame_id=ids,center_s=center,position=positions,rotation=rotations,
                  sub_weights=np.full(24,1./24),scene_seed=np.int64(seed))
    gray = grayscale(arrays["sharp"])
    truth,detected,_ = reference_tracks(gray[0],arrays["depth"],positions,rotations,max_depth=1.)
    visible = int(truth.shape[1])
    eligible = 0
    if visible:
        _,eligible_vector,_=score_track_endpoints({"sharp":gray},truth,2.,2.)
        eligible = int(eligible_vector.sum())
    dest = ROOT/"cases"/(name+".npz")
    temp = dest.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f,**arrays)
    temp.replace(dest)
    with np.load(dest) as saved:
        for ms in (2,8):
            k = str(ms)
            raw,enh,sums=saved["raw"+k],saved["photon"+k],saved["raw_sha"+k]
            for r,f,s in zip(raw,enh,sums,strict=True):
                assert sha(r)==s
                np.testing.assert_array_equal(f,filter_rgb(r,1000,ms))
    print(name,"published",flush=True)
    return dict(clip=name,frames=12,old_independent_rgb_and_sharp_matches=len(old),previous_GS2=sum(v[0]==2 for v in old.values()),
                archived_depth_and_object_id_matches=len(original_depth),read_back_filter_checks=24,
                near_sharp_detected=int(detected),near_geometrically_visible=visible,near_sharp_eligible=eligible)


def main():
    subprocess.run(["sha256sum","--quiet","-c","registration.sha256"],cwd=ROOT,check=True)
    assert os.sched_getaffinity(0)=={24,25,26,27}
    routes = read(ROOT/"design.json")["cases"]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(worker,routes))
    assert len(rows)==40
    result = dict(cases=rows,independent_train=40,window_frames=480,exposures=960,subsamples=23040,
                  old_rgb_and_sharp_matches=sum(r["old_independent_rgb_and_sharp_matches"] for r in rows),
                  old_gs2_matches=sum(r["previous_GS2"] for r in rows),
                  depth_and_id_matches=sum(r["archived_depth_and_object_id_matches"] for r in rows),
                  filter_matches=sum(r["read_back_filter_checks"] for r in rows),
                  near_eligible=sum(r["near_sharp_eligible"] for r in rows),
                  supported_train_routes=sum(r["near_sharp_eligible"]>0 for r in rows),
                  unsupported_train_routes=[r["clip"] for r in rows if not r["near_sharp_eligible"]])
    (ROOT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
