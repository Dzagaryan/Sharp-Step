"""A factorial oracle for per-tile optical depth and exact exposure timing."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"photon-first"),str(HERE.parent/"rgb-confirm")]
from experiment_noise import FRESH, HERE as FIRST, cal, cases, ex, load_model, mix, write_json
from repair import ClearedScene
from render import quadrature
from restoration_gs import true_poses


def project(xy, depth, pos, rot):
    ray = np.column_stack([np.ones(len(xy)), (191.5-xy[:,0])/276, (107.5-xy[:,1])/276])
    camera = np.einsum("nki,kij->nkj", (ray*depth[:,None])[:,None]-pos[None], rot)
    if np.any(camera[:,:,0] <= 0):
        raise ValueError("Local surface crosses the camera plane")
    projected = np.array([191.5,107.5])-276*camera[:,:,1:]/camera[:,:,:1]
    return (projected-xy[:,None]).astype("f4")


def measure():
    design = {c["clip_id"]:c for c in json.loads((FRESH/"design.json").read_text())["clips"]}
    archived = {(r["clip"],r["frame"]):r["metrics"] for r in json.loads((FIRST/"oracle-frames.json").read_text())}
    net = load_model(FIRST/"first_guided.pt")
    rows = []
    last = None
    for key,frame,raw,ref,_,_,_ in cases("transfer"):
        if key != last:
            camera = ClearedScene(FRESH/"motion"/f"{key}.npz",design[key]["scene_seed"],True)
            with np.load(FRESH/"motion"/f"{key}.npz") as z:
                poses = true_poses(z)[0]
            last = key
        center = camera.centers[frame:frame+1]
        xyz, rotation = camera.poses(center)
        camera.paint(xyz[0],rotation[0])
        depth = camera.depth.copy()
        assert np.all(np.isfinite(depth)) and np.min(depth)>0
        times, _ = quadrature(center,20,48)
        pos, rot = camera.poses(times[0])
        p48 = (pos-xyz[0]) @ rotation[0]
        r48 = rotation[0].T @ rot
        u = (np.arange(9)+.5)*4/9
        index = u.astype(int)
        frac = (u-index)[:,None]
        p9 = poses[frame][index]*(1-frac)+poses[frame][index+1]*frac
        r9 = Rotation.from_rotvec(p9[:,3:]).as_matrix()
        photon = cal.base_rgb(raw,True)
        labels = {}
        h,w = ref.shape[:2]
        blocks = [(x,y) for y in range(0,h,ex.CORE) for x in range(0,w,ex.CORE)]
        tiles = [depth[y:y+ex.CORE,x:x+ex.CORE] for x,y in blocks]
        known = np.array([np.median(v) for v in tiles])
        plane = np.full(len(known),1.5)
        locations = np.array(blocks)+(ex.CORE-1)/2
        old = ex.paths(poses[frame],locations)
        np.testing.assert_allclose(old, project(locations,plane,p9[:,:3],r9), atol=2e-6, rtol=1e-6)
        for name,dist,p,r in (("fixed",plane,p9[:,:3],r9),("depth",known,p9[:,:3],r9),
                              ("time",plane,p48,r48),("both",known,p48,r48),("rotation",plane,0*p9[:,:3],r9)):
            field = project(locations,dist,p,r)
            def lookup(_, xy):
                np.testing.assert_array_equal(xy, locations)
                return field
            with patch.object(ex,"paths",lookup):
                img = mix(photon,ex.restore(net,photon,poses[frame],.02),.5)
            psnr,ssim = ex.metrics(img,ref)
            labels[name] = dict(psnr=psnr,ssim=ssim,mse=float(np.mean((img.astype("f8")-ref)**2)))
        assert abs(labels["fixed"]["psnr"]-archived[key,frame]["truth"]["psnr"])<1e-8
        labels["blind"] = archived[key,frame]["blind"]
        rows.append(dict(clip=key,frame=frame,metrics=labels,median_depth_m=float(np.median(known)),
                         mean_within_tile_depth_iqr_m=float(np.mean([np.quantile(v,.75)-np.quantile(v,.25) for v in tiles]))))
    assert len(rows)==225
    write_json(HERE/"frames.json",rows)
    return rows


def report(rows):
    groups = {}
    for key in sorted({r["clip"] for r in rows}):
        records = [r for r in rows if r["clip"]==key]
        means = {}
        for k in records[0]["metrics"]:
            m = {f:np.mean([r["metrics"][k][f] for r in records]) for f in ("psnr","ssim","mse")}
            m["pooled"] = 10*np.log10(255**2/m["mse"])
            means[k]=m
        groups[key]=means
    contrasts = {}
    for a,b in (("both","fixed"),("depth","fixed"),("time","fixed"),("rotation","fixed"),("both","blind")):
        stats={}
        for m in ("psnr","ssim","pooled"):
            d=np.array([v[a][m]-v[b][m] for v in groups.values()])
            half=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            stats[m]=dict(delta=d.mean(),ci95=[d.mean()-half,d.mean()+half])
        contrasts[a+"-"+b]=stats
    heterogeneity={}
    d=np.array([r["metrics"]["both"]["psnr"]-r["metrics"]["fixed"]["psnr"] for r in rows])
    for k in ("median_depth_m","mean_within_tile_depth_iqr_m"):
        v=np.array([r[k] for r in rows])
        med=np.median(v)
        heterogeneity[k]=dict(median=med,delta_below_or_equal=d[v<=med].mean(),delta_above=d[v>med].mean())
    write_json(HERE/"results.json",dict(routes=groups,contrasts=contrasts,frame_descriptions=heterogeneity))


if __name__=="__main__":
    report(measure())
