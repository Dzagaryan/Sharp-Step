"""Global-shutter nonblind reconstruction using all five FLU camera-pose knots."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from restoration_gs import CORPUS, HEIGHT, WIDTH, FOCAL, ROOT, load_poses, rays, true_poses
from score_restoration_gs import grayscale, measure, reference_tracks, window_starts

OUT = ROOT / "runs/go2-gs-headroom-v1"
OFFICIAL = ROOT / "runs/go2-gs-restoration-v1"
WEIGHTS = np.array([1,4,2,4,1],dtype=np.float32)/12
ITERATES = (0,2,4,6)
Y,X = np.mgrid[:HEIGHT,:WIDTH].astype(np.float32)
PIXELS = np.stack((X,Y),axis=-1)
RAYS = rays()


def projection(rays_flu, pose, depth):
    """Reference to source displacement in native u,v pixels for each scene ray."""
    z = depth if np.isscalar(depth) else depth[...,None]
    points = (rays_flu*z-pose[:3]) @ Rotation.from_rotvec(pose[3:]).as_matrix().astype(np.float32)
    projected = -FOCAL*points[...,1:]/points[...,:1].clip(min=.05)
    base = -FOCAL*rays_flu[...,1:]/rays_flu[...,:1]
    return np.ascontiguousarray(projected - base,dtype=np.float32)


def isotropic_radius(train):
    variances=[]
    center_ray = np.array([1.,0.,0.],dtype=np.float32)
    for clip in train:
        with np.load(CORPUS/"motion"/f"{clip['clip_id']}.npz") as z:
            poses = true_poses(z)[0]
        for exposure in poses:
            values=np.stack([projection(center_ray,k,1.5) for k in exposure])
            mean=WEIGHTS@values
            variance=WEIGHTS@np.sum((values-mean)**2,axis=-1)
            variances.append(variance)
    # Four equally weighted off-centre probes with total mass 2/3.
    return float(np.sqrt(np.mean(variances)/(2/3)))


def remap(frame, coordinates):
    return cv2.remap(frame,coordinates[0],coordinates[1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def fixed_map(grid):
    return cv2.convertMaps(grid,None,cv2.CV_16SC2)


def warp_operator(pose,depth,radius):
    if pose is None:
        shifts = [np.array(d,dtype=np.float32)*radius for d in ((1,0),(-1,0),(0,0),(0,1),(0,-1))]
        shifts = [np.broadcast_to(d,PIXELS.shape) for d in shifts]
        weights=[1/6,1/6,1/3,1/6,1/6]
    else:
        shifts = [projection(RAYS,p,depth) for p in pose]
        weights=WEIGHTS
    mapping = []
    for i,(displacement,weight) in enumerate(zip(shifts,weights,strict=True)):
        if i==2:
            mapping.append((weight,None,None))
            continue
        inverse = PIXELS - displacement
        if pose is not None:
            for _ in range(2):
                inverse=PIXELS-remap(displacement,fixed_map(inverse))
        mapping.append((weight,fixed_map(inverse),fixed_map(PIXELS+displacement)))
    return mapping


def solve(raw,mapping,needed):
    """Projected Landweber-style updates with normalized backprojection and RGB anchor."""
    observed=raw.astype(np.float32)/255
    latent=observed.copy()
    outputs={0:raw}
    for step in range(1,max(needed)+1):
        synthetic = sum(weight*(latent if src is None else remap(latent,src)) for weight,src,_ in mapping)
        error = observed - synthetic
        residual = sum(weight*(error if ref is None else remap(error,ref)) for weight,_,ref in mapping)
        latent=(latent+.75*(residual-.08*(latent-observed))).clip(0.,1.)
        if step in needed:
            outputs[step]=(latent*255).round().astype(np.uint8)
    return outputs


def specs(split):
    clips=json.loads((CORPUS/"design.json").read_text())["clips"]
    if split=="train":
        picked=[]
        for surface in sorted({r["surface"] for r in clips if r["split"]=="train"}):
            picked.extend([r for r in clips if r["split"]=="train" and r["surface"]==surface][:2])
        return sorted(picked,key=lambda r:r["clip_id"])
    return [r for r in clips if r["split"]==split]


def score_clip(spec,split,radius,selected):
    name=spec["clip_id"]
    starts=window_starts(spec)
    with np.load(CORPUS/"frames"/f"{name}.npz") as z:
        raw,sharp,depth=z["blur_20ms"],z["target"],z["depth_z_m"]
    poses,origins,ro=load_poses(name,True)
    results=[]
    if split=="train":
        plan={arm:list(ITERATES) for arm in ("S","oracle_depth")}
    else:
        shared=selected["shared_iterations"]
        oracle=selected["oracle_iterations"]
        plan={arm:sorted({shared,2}) for arm in ("rgb_prior","S","C","oracle_pose","oracle_depth")}
        plan["oracle_depth"]=sorted({shared,oracle,2})
    for start in starts:
        window=slice(start,start+12)
        s=sharp[window]
        truth,n,_=reference_tracks(grayscale(s[:1])[0],depth[window],origins[window],ro[window],max_depth=1.)
        metrics={arm:measure(images,s,truth) for arm,images in (("raw",raw[window]),("sharp",s))}
        for arm,steps in plan.items():
            key = {"S":"S_joint","C":"C_joint","oracle_depth":"oracle","oracle_pose":"oracle"}.get(arm)
            images={i:[] for i in steps}
            for k in range(start,start+12):
                motion=None if key is None else poses[key][k]
                operator=warp_operator(motion,depth[k] if arm=="oracle_depth" else 1.5,radius)
                estimates=solve(raw[k],operator,steps)
                for step in steps:
                    images[step].append(estimates[step])
            for step,frames in images.items():
                metrics[f"{arm}_{step}"]=measure(np.stack(frames),s,truth)
        results.append(dict(start_frame=start,near_detected=int(n),near_visible=truth.shape[1],scores=metrics))
    return dict(clip=name,surface=spec["surface"],seed=spec["seed"],profile=spec["profile"],windows=results)


def select(train):
    from summarize_restoration_gs import aggregate
    rows=[json.loads((OUT/"train"/f"{r['clip_id']}.json").read_text()) for r in train]
    budgets={}
    for arm in ("S","oracle_depth"):
        stats={}
        for i in ITERATES:
            a=[aggregate(r,f"{arm}_{i}",[0,1,2]) for r in rows]
            stats[i]=dict(mean_psnr_db=float(np.mean([v["psnr_db"] for v in a])),
                          mean_epe=float(np.mean([v["epe_px192"] for v in a if v["epe_px192"] is not None])))
        legal=[i for i in ITERATES if stats[i]["mean_psnr_db"]>=stats[0]["mean_psnr_db"]]
        budgets[arm]={"training":stats,"selected":min(legal,key=lambda i:(stats[i]["mean_epe"],i))}
    return dict(shared_iterations=budgets["S"]["selected"],oracle_iterations=budgets["oracle_depth"]["selected"],
                candidates=budgets)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("radius","train","select","validation","test"))
    parser.add_argument("--clips",nargs="+")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    train=specs("train")
    if args.stage=="radius":
        (OUT/"radius.json").write_text(json.dumps({"radius_px":isotropic_radius(train),"train_ids":[r["clip_id"] for r in train]},indent=2)+"\n")
    elif args.stage=="select":
        (OUT/"selection.json").write_text(json.dumps(select(train),indent=2)+"\n")
    else:
        if args.stage=="test" and not (OFFICIAL/"joint-test-freeze.json").exists():
            raise RuntimeError("Joint freeze required")
        selected=None if args.stage=="train" else json.loads((OUT/"selection.json").read_text())
        radius=json.loads((OUT/"radius.json").read_text())["radius_px"]
        folder=OUT/args.stage
        folder.mkdir(exist_ok=True)
        for spec in specs(args.stage):
            name=spec["clip_id"]
            if args.clips and name not in args.clips:
                continue
            file=folder/f"{name}.json"
            if not file.exists():
                started=perf_counter()
                row=score_clip(spec,args.stage,radius,selected)
                row["elapsed_s"]=perf_counter()-started
                partial=file.with_suffix(".partial")
                partial.write_text(json.dumps(row,indent=2)+"\n")
                partial.replace(file)
                print(name,round(row["elapsed_s"],3),flush=True)
