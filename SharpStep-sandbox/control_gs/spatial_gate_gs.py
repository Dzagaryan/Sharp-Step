"""Learn an image-conditioned spatial confidence gate for causal GS20 reconstruction."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from headroom_gs import solve, warp_operator, specs as six_train
from restoration_gs import CORPUS, HEIGHT, WIDTH, ROOT, load_poses
from score_restoration_gs import grayscale, measure, reference_tracks, window_starts

OUT=ROOT/"runs/go2-gs-spatial-gate-v1"
RADIUS=.7947584823156942
SCALES=(0.,.5,1.,1.5)
INDICES=np.arange(2,150,15)
HALF_Y,HALF_X=np.mgrid[:HEIGHT//2,:WIDTH//2].astype(np.float32)
# Lookup breakpoints in inverse metres, linear luminance/255, inverse metres and uint8 RMS.
BINS=((.35,.65,1.1,1.8),(.008,.025,.06,.13),(.05,.20,.60),(1.,3.,8.,18.))
SHAPE=tuple(len(b)+1 for b in BINS)
COUNT=int(np.prod(SHAPE))


def permitted(split):
    all_clips=json.loads((CORPUS/"design.json").read_text())["clips"]
    assert split in ("train","validation")
    selected=[r for r in all_clips if r["split"]==split]
    assert all(int(r["clip_id"])<=50 for r in selected)
    return selected


def checked_path(clip):
    if not 1<=int(clip)<=50:
        raise ValueError("Prior test cannot be accessed in the spatial gate study")
    return CORPUS/"frames"/f"{clip}.npz"


def sample_points(raw,clip,frame):
    rng=np.random.default_rng((520167,int(clip),int(frame)))
    gray=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY).astype(np.float32)
    edge=np.abs(cv2.Laplacian(gray,cv2.CV_32F)).ravel()
    # Positive support at every position, plus oversampling fine structure.
    prob=(1+edge.astype(np.float64));prob/=prob.sum()
    size=HEIGHT*WIDTH
    return np.r_[rng.integers(0,size,384),rng.choice(size,384,p=prob)]


def depth_inputs(raw):
    im=cv2.resize(raw,(WIDTH//2,HEIGHT//2),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    lum=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    sm=cv2.GaussianBlur(lum,(7,7),1.4)
    texture=cv2.GaussianBlur(np.abs(lum-sm),(3,3),0)
    chans=[HALF_X/(WIDTH/2),HALF_Y/(HEIGHT/2),*cv2.split(im),
           im[:,:,0]-im[:,:,2],im[:,:,1]-im[:,:,2],sm,texture,
           cv2.Sobel(lum,cv2.CV_32F,1,0,ksize=3,scale=.125),
           cv2.Sobel(lum,cv2.CV_32F,0,1,ksize=3,scale=.125)]
    return np.ascontiguousarray(np.stack(chans,axis=-1),dtype=np.float32)


def fit_depth():
    ids=[];features=[];truth=[]
    for row in permitted("train"):
        clip=row["clip_id"]
        with np.load(checked_path(clip)) as z:
            rgb,depth=z["blur_20ms"],z["depth_z_m"]
        for i in INDICES:
            ix=sample_points(rgb[i],clip,i)
            yy,xx=np.divmod(ix,WIDTH)
            features.append(depth_inputs(rgb[i])[yy//2,xx//2]);truth.append(1./depth[i].ravel()[ix].clip(.15,8.))
            ids.extend([int(clip)]*len(ix))
    x=np.concatenate(features);y=np.concatenate(truth).astype(np.float32)
    ids=np.array(ids)
    for label,mask in (("all",ids>=0),("even",ids%2==0),("odd",ids%2!=0)):
        cv2.setRNGSeed(520167)
        model=cv2.ml.RTrees_create()
        model.setMaxDepth(8);model.setMinSampleCount(50)
        model.setActiveVarCount(6)
        model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,14,0.))
        assert model.train(x[mask],cv2.ml.ROW_SAMPLE,y[mask])
        model.save(str(OUT/f"depth-{label}.xml"))


def estimate_inputs(raw,model):
    feats=depth_inputs(raw)
    pred=model.predict(feats.reshape(-1,feats.shape[-1]))[1].reshape(feats.shape[:2])
    inv=cv2.resize(pred,(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR).clip(.125,1/.15)
    bounds=np.ones((9,9),np.uint8)
    uncertainty=cv2.dilate(inv,bounds)-cv2.erode(inv,bounds)
    gray=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=.125)
    dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,scale=.125)
    texture=cv2.GaussianBlur(cv2.magnitude(dx,dy),(3,3),0)
    return np.reciprocal(inv), (inv,texture,uncertainty)


def restored(raw,pose,depth):
    return solve(raw,warp_operator(pose,depth,RADIUS),[4])[4]


def lookup_indices(known,res):
    rms=np.sqrt(np.mean(res*res,axis=-1))
    return np.ravel_multi_index(tuple(np.searchsorted(b,v) for b,v in zip(BINS,(*known,rms))),SHAPE)


def histogram(clip):
    with np.load(checked_path(clip)) as z:
        rgb,target=z["blur_20ms"],z["target"]
    model=cv2.ml.RTrees_load(str(OUT/f"depth-{'even' if int(clip)%2 else 'odd'}.xml"))
    pose=load_poses(clip,False)[0]
    total={k:np.zeros((2,COUNT),np.float64) for k in ("motion","image")}
    for i in INDICES:
        raw=rgb[i];obs=raw.astype(np.float32)
        d,known=estimate_inputs(raw,model);ix=sample_points(raw,clip,i)
        err=target[i].astype(np.float32)-obs
        for arm in ("rgb","S_joint","C_joint"):
            filtered=restored(raw,None if arm=="rgb" else pose[arm][i],d)
            residual=filtered.astype(np.float32)-obs
            numerator=(residual*err).sum(-1).ravel()[ix]
            denom=(residual*residual).sum(-1).ravel()[ix]
            labels=lookup_indices(known,residual).ravel()[ix]
            group="image" if arm=="rgb" else "motion"
            total[group][0]+=np.bincount(labels,weights=numerator,minlength=COUNT)
            total[group][1]+=np.bincount(labels,weights=denom,minlength=COUNT)
    np.savez(OUT/"histograms"/f"{clip}.npz",**total)


def fit_gate():
    clips=permitted("train")
    totals={k:np.zeros((2,COUNT),np.float64) for k in ("motion","image")}
    for clip in clips:
        with np.load(OUT/"histograms"/(clip["clip_id"]+".npz")) as z:
            for group in totals:totals[group]+=z[group]
    weights={}
    for group,vals in totals.items():
        num,den=vals
        global_alpha=np.clip(num.sum()/max(den.sum(),1),0,1)
        # Shrink sparse bins by the equivalent residual energy of 16 RMS=4 samples.
        # Count the two pooled motion observations per acquisition proportionally.
        prior=16*3*4**2*(2 if group=="motion" else 1)
        weights[group]=np.clip((num+prior*global_alpha)/(den+prior),0,1).astype(np.float32)
    np.savez(OUT/"gate.npz",**weights)


def blend(raw,residual,alpha,scale):
    if scale==0:
        return raw
    return (raw.astype(np.float32)+residual*np.clip(scale*alpha,0,1)[...,None]).round().clip(0,255).astype(np.uint8)


def decode(raw,pose,depth,known,weights):
    res=restored(raw,pose,depth).astype(np.float32)-raw
    alpha=weights[lookup_indices(known,res)]
    return res,alpha


def loose_psnr(rgb,sharp):
    mse=((rgb.astype(np.float32)-sharp.astype(np.float32))**2).mean((1,2,3))
    return float((-10*np.log10((mse/(255**2)).clip(1.e-12))).mean())


def describe(images,sharp,truth):
    return measure(images,sharp,truth) | {"full_psnr_db":loose_psnr(images,sharp)}


def label(scale):
    return str(scale).replace(".","p")


def evaluate(spec,split):
    clip=spec["clip_id"]
    with np.load(checked_path(clip)) as z:
        rgb,sharp,depth=z["blur_20ms"],z["target"],z["depth_z_m"]
    poses,origin,rotation=load_poses(clip,True)
    depth_kind="all" if split=="validation" else ("even" if int(clip)%2 else "odd")
    model=cv2.ml.RTrees_load(str(OUT/f"depth-{depth_kind}.xml"))
    with np.load(OUT/"gate.npz") as z:weights={k:z[k] for k in z}
    selection={} if split=="calibration" else json.loads((OUT/"scales.json").read_text())
    rows=[];depth_errors=[]
    for first in window_starts(spec):
        idx=np.arange(first,first+12);s=sharp[idx]
        geo,n,_=reference_tracks(grayscale(s[:1])[0],depth[idx],origin[idx],rotation[idx],max_depth=1.)
        imgs={"raw":list(rgb[idx]),"sharp":list(s)}
        for i in idx:
            raw=rgb[i]
            d,known=estimate_inputs(raw,model)
            near=depth[i]<=1.
            depth_errors.append([float((np.abs(d[near]-depth[i][near])).mean()) if near.any() else None,
                                 float((np.abs(d-depth[i])).mean())])
            for arm,key in (("S","S_joint"),("C","C_joint"),("rgb",None)):
                group="image" if key is None else "motion"
                r,g=decode(raw,None if key is None else poses[key][i],d,known,weights[group])
                if split=="calibration":
                    for scale in SCALES:
                        imgs.setdefault(arm+"_"+label(scale),[]).append(blend(raw,r,g,scale))
                else:
                    imgs.setdefault(arm,[]).append(blend(raw,r,g,selection[group]))
                    if arm!="rgb":
                        imgs.setdefault(arm+"_unit",[]).append(blend(raw,r,g,1.))
            if split=="validation":
                r,g=decode(raw,poses["oracle"][i],depth[i],known,weights["motion"])
                err=s[i-first].astype(np.float32)-raw.astype(np.float32)
                best=np.clip((r*err).sum(-1)/np.maximum((r*r).sum(-1),1.),0.,1.)
                imgs.setdefault("oracle_learned",[]).append(blend(raw,r,g,selection["motion"]))
                imgs.setdefault("oracle_target_alpha",[]).append(blend(raw,r,best,1.))
                imgs.setdefault("oracle_ungated",[]).append(blend(raw,r,np.ones_like(g),1.))
        scores={k:describe(np.stack(v),s,geo) for k,v in imgs.items()}
        rows.append(dict(start_frame=first,near_detected=int(n),near_visible=geo.shape[1],scores=scores))
    return dict(clip=clip,surface=spec["surface"],windows=rows,depth_error_near_m=float(np.nanmean(np.array(depth_errors,float)[:,0])),
                depth_error_all_m=float(np.mean(np.array(depth_errors,float)[:,1])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("depth","histogram","gate","calibration","validation"));p.add_argument("--clips",nargs="+")
    args=p.parse_args()
    cv2.setNumThreads(1)
    if args.stage=="depth":
        fit_depth();return
    if args.stage=="gate":
        fit_gate();return
    split="validation" if args.stage=="validation" else "train"
    clips=permitted(split)
    if args.stage=="calibration":
        allowed={v["clip_id"] for v in six_train("train")}
        clips=[r for r in clips if r["clip_id"] in allowed]
    folder=OUT/("histograms" if args.stage=="histogram" else args.stage);folder.mkdir(exist_ok=True)
    for spec in clips:
        name=spec["clip_id"]
        if args.clips and name not in args.clips:continue
        if args.stage=="histogram":
            file=folder/f"{name}.npz"
            if file.exists():continue
            histogram(name)
        else:
            file=folder/f"{name}.json"
            if file.exists():continue
            r=evaluate(spec,args.stage);tmp=file.with_suffix(".partial")
            tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(file)
        print(name,flush=True)


if __name__=="__main__":main()
