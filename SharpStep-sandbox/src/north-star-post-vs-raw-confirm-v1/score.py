"""Frozen matched-frame POST vs RAW analysis on the twelve new physics starts."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0, str(RUNS/"four-stage-command-matched-slow-v1"))
import match
from live_camera import source, restore

SUPPORT = ("visible", "eligible", "initial")
STAGES = ("raw", "raw_photon", "warp", "warp_photon", "post")
CONTRASTS = (("raw","post"), ("raw","raw_photon"), ("raw","warp"),
             ("warp","warp_photon"), ("warp_photon","post"), ("raw_photon","post"))


def load_json(file):
    return json.loads(file.read_text())


def save(file, value):
    file.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


def track_case(spec):
    design = load_json(HERE/"design.json")
    ids = design["primary_frame_ids"]
    assert ids == list(range(6,66))
    rid = spec["clip_id"]
    case = HERE/"cases"/(rid+"-B-gyro")
    frames = load_json(case/"events.json")["frames"]
    with np.load(case/"vision/frames.npz") as z:
        raw, post, centers, durations = z["raw"], z["enhanced"], z["centers_s"], z["ms"]
    warp = np.load(case/"vision/warp.npy",mmap_mode="r")
    assert raw.shape == post.shape == warp.shape == (72,216,384,3)
    match.D = design
    scene, data = match.geometry(case,spec,centers)
    lens = (design["wide_fx_px"],design["wide_fx_px"],design["cx_px"],design["cy_px"])
    readout = design["readout_ms"]/1000
    gray = {stage:[] for stage in ("sharp",*STAGES)}
    photo = {stage:[] for stage in STAGES}
    for i, row in enumerate(frames):
        assert row["frame"]==i and row["center_s"]==centers[i] and row["exposure_ms"]==durations[i]
        e, white = int(durations[i]), row["white"]
        w, enhanced = restore(raw[i],np.array(row["post_twist"]),lens,e,white,readout)
        assert np.array_equal(w,warp[i]) and np.array_equal(enhanced,post[i])
        f = source.filter_rgb_exact(w,white*8/e,e)
        raw_f = source.filter_rgb_exact(raw[i],white*8/e,e)
        images = dict(sharp=scene[i],raw=raw[i],warp=w,warp_photon=f,raw_photon=raw_f,post=enhanced)
        for mode,image in images.items():
            gray[mode].append(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY))
            if mode in STAGES and i in ids:
                photo[mode].append(match.db(image,scene[i]))
    data["gray"] = {k:np.stack(v) for k,v in gray.items()}
    means = {k:dict(full=float(np.mean(v,axis=0)[0]),crop8=float(np.mean(v,axis=0)[1])) for k,v in photo.items()}
    windows = []
    for start in ids[::12]:
        xyz, tags = match.track.landmarks(data,start)
        w = match.track.track(data,start,xyz,tags)
        masks = dict(visible=w["visible"],eligible=w["eligible"],initial=np.ones(len(xyz),dtype=bool))
        out = dict(start=start,geometry_loss=w["lost"])
        for key, mask in masks.items():
            n = int(mask.sum())
            out[key] = dict(n=n)
            for mode in STAGES:
                out[key][mode] = dict(epe=float(w["errors"][mode][mask].mean()) if n else None,
                                      retain=float(100*w["alive"][mode][mask].mean()) if n else None)
        windows.append(out)
    return dict(route=rid,terrain=spec.get("terrain"),frames=len(ids),exact_raw_warp_post=len(frames),photo=means,windows=windows)


def summarize(routes):
    result = {}
    for key in SUPPORT:
        count = dict(windows=0,points=0,routes=0)
        scores = {}
        for r in routes:
            windows = [w[key] for w in r["windows"] if w[key]["n"]]
            count["windows"] += len(windows)
            count["points"] += sum(w["n"] for w in windows)
            if windows:
                count["routes"] += 1
                scores[r["route"]] = {s:dict(epe=float(np.mean([w[s]["epe"] for w in windows])),
                                              retain=float(np.mean([w[s]["retain"] for w in windows]))) for s in STAGES}
        contrasts = {}
        for left,right in CONTRASTS:
            byroute = list(scores.values())
            contrasts[f"{left}_to_{right}"] = dict(
                epe=match.interval([v[left]["epe"]-v[right]["epe"] for v in byroute]),
                retention=match.interval([v[right]["retain"]-v[left]["retain"] for v in byroute]),
                full=match.interval([v["photo"][right]["full"]-v["photo"][left]["full"] for v in routes]),
                crop8=match.interval([v["photo"][right]["crop8"]-v["photo"][left]["crop8"] for v in routes]),
            )
        means = {s:dict(epe=match.interval([v[s]["epe"] for v in scores.values()]),
                        retention=match.interval([v[s]["retain"] for v in scores.values()]),
                        full=match.interval([v["photo"][s]["full"] for v in routes]),
                        crop8=match.interval([v["photo"][s]["crop8"] for v in routes])) for s in STAGES}
        result[key] = dict(count=count,contrasts=contrasts,means=means,routes=scores)
    return result


def main():
    cv2.setNumThreads(1)
    design = load_json(HERE/"design.json")
    specs = design["clips"]
    assert len(specs)==12
    assert all((HERE/"cases"/(s["clip_id"]+"-B-gyro")/"finished.txt").is_file() for s in specs)
    with ProcessPoolExecutor(2) as pool:
        routes = list(pool.map(track_case,specs))
    result = summarize(routes)
    p = result["visible"]["contrasts"]["raw_to_post"]
    thresholds = dict(epe=.020,retention=-3.,full=-.10,crop8=-.10)
    gates = {m:p[m]["n"]==12 and p[m]["lo"]>=v for m,v in thresholds.items()}
    save(HERE/"routes.json",routes)
    save(HERE/"results.json",dict(registered_bounds=thresholds,passed=gates,groups=result))


if __name__=="__main__":
    main()
