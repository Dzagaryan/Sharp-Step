"""Score image and 12-frame geometry on the same registered raw bytes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import time
import cv2
import numpy as np
from images import HERE, reference, optics

sys.path.insert(0,str(HERE.parent))
from fusion import GRID, RAYS, measured_rotation, merge, rotation_map, sample
sys.path.insert(0,str(HERE.parents[1]/"task-aware-restoration/color-confirm/portable"))
from preserve_photon_luminance import restore_color
import tracking

MODES = ("fixed4", "fixed8", "fixed12", "fixed20", "fixed4_color", "fixed8_color", "fixed12_color", "fixed20_color",
         "dense", "gyro", "gyro_dense", "dense_color")
STANDARD = dict(tracking.LK)


def measure_trajectories(gray, truth, n):
    out = {}
    active = gray
    for name in ("standard","gaussian"):
        if name=="gaussian":
            active = [cv2.GaussianBlur(g,(0,0),1.) for g in gray]
            tracking.LK = dict(STANDARD, winSize=(11,11), maxLevel=3)
        else:
            tracking.LK = STANDARD
        try:
            xy, _, _, _ = tracking.track("stock", active, np.arange(12)/30, truth[0], None)
        finally:
            tracking.LK = STANDARD
        error = np.linalg.norm(xy-truth, axis=-1)/2
        ret = np.logical_and.accumulate(np.isfinite(error)&(error<=.75), axis=0)[-1]
        loss = np.clip(np.nan_to_num(error[-1], nan=2.), 0, 2)
        out[name] = {}
        for scope, vec in (("all", slice(0,n)), ("near",slice(n,None))):
            if len(loss[vec]):
                out[name][scope] = dict(n=len(loss[vec]), epe=float(loss[vec].mean()), ret=float(ret[vec].mean()*100))
    return out


def metric(images, target):
    psnr, pooled = [], []
    for q,s in zip(images, target):
        dist = (q.astype(float)-s)**2
        err = np.array([dist.mean(),dist[8:-8,8:-8].mean()])
        pooled.append(err)
        psnr.append(10*np.log10(255**2/err))
    return dict(db=np.mean(psnr,axis=0).tolist(), mse=np.mean(pooled,axis=0).tolist())


def scene(spec):
    rid = spec["clip_id"]
    out = HERE/"scores"/(rid+".json")
    if out.exists():
        return rid
    src = HERE/"images"/rid
    while not (src/"complete.json").exists():
        time.sleep(.5)
    windows = reference.read(src/"complete.json")["windows"]
    details = []
    if windows:
        with np.load(HERE/"motion"/(rid+".npz")) as z:
            clock, arrivals, gyro = reference.sensors(z)
    for start in windows:
        with np.load(src/(str(start)+".npz")) as z:
            sharp, truth, n, ts = z["sharp"][1:], z["truth"], int(z["n_all"]), z["centers"]
            assert n>0 and len(ts)==13
            for light in (50, 200, 1000):
                video = {}
                for ms in optics.DURATIONS:
                    camera = z[f"raw_{light}_{ms}"]
                    photos = [optics.filter_rgb_exact(np.ascontiguousarray(v),light,ms) for v in camera]
                    if ms==8:
                        main = photos
                    q = photos[-12:]
                    video["fixed"+str(ms)] = q
                    video[f"fixed{ms}_color"] = [restore_color(v) for v in q]
                derived = {k:[] for k in ("dense","gyro","gyro_dense","dense_color")}
                for j in range(1,13):
                    prev, cur = main[j-1:j+1]
                    ts0, ts1 = ts[j-1:j+1]
                    use = arrivals <= ts1+.004+1e-12
                    rot = measured_rotation(clock[use],gyro[use],ts0,ts1,ts1+.004)
                    pre = rotation_map(rot)
                    current = cv2.cvtColor(cur,cv2.COLOR_RGB2GRAY)
                    past = cv2.cvtColor(prev,cv2.COLOR_RGB2GRAY)
                    gated = light!=50
                    for k in ("dense", "gyro", "gyro_dense"):
                        if k=="gyro":
                            coords = pre
                        else:
                            f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
                            init = past if k=="dense" else sample(past,pre)
                            delta = f.calc(current,init,None)
                            coords = GRID+delta if k=="dense" else GRID+delta+sample(pre-GRID,GRID+delta)
                        derived[k].append(merge(prev,cur,coords,gated))
                    derived["dense_color"].append(restore_color(derived["dense"][-1]))
                video.update(derived)
                result, grays = {}, {}
                for k in MODES:
                    seq = video[k]
                    gray = [cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in seq]
                    metrics = metric(seq,sharp)
                    if k.endswith("_color"):
                        origin = k.removesuffix("_color")
                        for a,b in zip(gray,grays[origin]):
                            np.testing.assert_array_equal(a,b)
                        metrics["tracks"] = result[origin]["tracks"]
                    else:
                        grays[k] = gray
                        metrics["tracks"] = measure_trajectories(gray,truth,n)
                    result[k] = metrics
                details.append(dict(start=start, light=light, methods=result))
    reference.write_json(out,dict(rid=rid, windows=windows, outcomes=details))
    return rid


if __name__=="__main__":
    cv2.setNumThreads(1)
    rows = reference.read(HERE/"design.json")["clips"]
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(scene,rows):
            print("scored", r, flush=True)
