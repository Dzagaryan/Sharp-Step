"""Evaluate temporal-order-invariant blur geometry and a fixed local inverse on actual GS8 recordings."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
SRC=RUNS/"north-star-preview-confirm-v1"
PRE=RUNS/"north-star-preview-mechanism-v1"
sys.path.insert(0,str(PRE))
from new_audit import C, OFFSETS, Rotation, Slerp, np, pred, projected_pixels, take
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from photon_restore import filter_rgb
from render import CX, CY, FX, Renderer, to_uint8
from evaluate_feature_tracks import grayscale, reference_tracks, score_track_endpoints

OFF=(np.arange(24)+.5)/24*.008-.004
IDS=np.arange(36,48)
HEIGHT, WIDTH=216,384
YS,XS=np.mgrid[:HEIGHT+1:8,:WIDTH+1:8]
SMALL_RAYS=np.stack((np.ones(XS.shape),(CX-XS)/FX,(CY-YS)/FX),axis=-1)
FY,FX_GRID=np.mgrid[:HEIGHT,:WIDTH].astype("f4")/8
EXPAND_MAPS=cv2.convertMaps(FX_GRID,FY,cv2.CV_16SC2)
AX=np.array([[-.5,0,.5]],np.float32)
AXX=np.array([[1,-2,1]],np.float32)
KERNELS=(AX,AX.T,AXX,AX.T@AX,AXX.T)
ARMS=("raw","filter","native_S","moment_S","moment_C","moment_ideal")


def read(path):
    return json.loads(path.read_text())


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def truth_path(d):
    t=d["time_s"]
    p=d["camera_position_m"]
    slerp=Slerp(t,Rotation.from_quat(d["camera_orientation_wxyz"][:,[1,2,3,0]]))
    centers=C[IDS]
    times=centers[:,None]+OFF
    p0=np.stack([np.interp(centers,t,col) for col in p.T],axis=-1)
    p1=np.stack([np.interp(times,t,col) for col in p.T],axis=-1)
    rot0=slerp(centers).as_matrix()
    rot=slerp(times.ravel()).as_matrix().reshape(len(IDS),24,3,3)
    inv=rot0.transpose(0,2,1)
    delta_p=np.einsum('fij,ftj->fti',inv,p1-p0[:,None])
    rv=Rotation.from_matrix((inv[:,None]@rot).reshape(-1,3,3)).as_rotvec().reshape(delta_p.shape)
    return np.concatenate((delta_p,rv),axis=-1),p0,rot0


def subposes(native):
    return np.stack([np.stack([np.interp(OFF,OFFSETS,col) for col in x.T],axis=1) for x in native[IDS]])


def spatial_errors(a,b):
    delta=a-b
    ordered=float(np.mean(np.sum(delta*delta,axis=-1)))
    centroid=float(np.mean(np.sum((a.mean(axis=0)-b.mean(axis=0))**2,axis=-1)))
    costs=[]
    for before,after in zip(a.transpose(1,0,2),b.transpose(1,0,2)):
        mat=cdist(before,after,metric="sqeuclidean")
        i,j=linear_sum_assignment(mat)
        costs.append(mat[i,j].mean())
    unordered=float(np.mean(costs))
    assert centroid<=unordered+1e-9 and unordered<=ordered+1e-9
    return dict(ordered=ordered,psf_w2=unordered,centroid=centroid)


def moment_map(path,z):
    p=SMALL_RAYS*(z if np.isscalar(z) else z[...,None])
    rotation=Rotation.from_rotvec(path[:,3:]).as_matrix()
    delta=p[None]-path[:,None,None,:3]
    local=np.einsum("thwi,tij->thwj",delta,rotation)
    u=CX-FX*local[:,:,:,1]/local[:,:,:,0]-XS
    v=CY-FX*local[:,:,:,2]/local[:,:,:,0]-YS
    m=np.stack((u.mean(0),v.mean(0),(u*u).mean(0),(u*v).mean(0),(v*v).mean(0)),axis=-1).astype("f4")
    dense=cv2.remap(m,*EXPAND_MAPS,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    mx,my,xx,xy,yy=np.moveaxis(dense,2,0)
    factor=np.minimum(1.,1.5/np.sqrt(np.maximum(xx+yy,1e-20)))
    return tuple((w[...,None]).astype("f4") for w in (mx*factor,my*factor,(mx*mx-xx/2)*factor**2,
                    (2*mx*my-xy)*factor**2,(my*my-yy/2)*factor**2))


def restore(clean,fields):
    offset=np.zeros(clean.shape,np.float32)
    for k,field in zip(KERNELS,fields):
        grad=cv2.filter2D(clean,cv2.CV_32F,k,borderType=cv2.BORDER_REFLECT101)
        offset+=field*grad
    return np.rint(np.clip(clean.astype("f4")+np.clip(offset,-12.,12.),0,255)).astype("u1")


def selfcheck():
    rng=np.random.default_rng(172)
    image=rng.integers(0,256,(HEIGHT,WIDTH,3),dtype='u1')
    zero=np.zeros((24,6),float)
    assert np.array_equal(restore(image,moment_map(zero,1.5)),image)
    path=zero.copy(); path[:,1]=2./FX*.75
    # Frontoparallel translation by 0.75 native pixel. A ramp with slope four shifts by three levels.
    xx=np.arange(WIDTH); ramp=np.broadcast_to(((xx%48)*4+25)[None,:,None],image.shape).astype("u1").copy()
    moved=restore(ramp,moment_map(path,2.))
    assert np.all(moved[:,10:36].astype(int)-ramp[:,10:36]==3)
    geom=projected_pixels(path[None],1.)[0]
    assert spatial_errors(geom,geom[::-1])["psf_w2"]<1e-15
    jiggle=zero.copy();jiggle[:,1]=np.linspace(-.02,.02,24)
    geom=projected_pixels(jiggle[None],1.)[0];diag=spatial_errors(geom,geom[::-1])
    assert diag["psf_w2"]<1e-15 and diag["ordered"]>1


def score_images(sharp,depth,xyz,rot,images):
    gray={"sharp":grayscale(sharp),**{k:grayscale(np.stack(v)) for k,v in images.items()}}
    known,detected,_=reference_tracks(gray["sharp"][0],depth,xyz,rot,max_depth=1.)
    data={}
    if known.shape[1]:
        live,eligible,err=score_track_endpoints(gray,known,2.,2.)
    n=int(eligible.sum()) if known.shape[1] else 0
    for k,stack in images.items():
        img=np.stack(stack)
        diff=img.astype('f4')-sharp
        def db(v):
            return float(np.mean(10*np.log10(255**2/np.mean(v*v,axis=(1,2,3),dtype=np.float64))))
        data[k]=dict(epe=float(np.mean(err[k])) if n else None,retention=float(live[k][-1,eligible].mean()) if n else None,
                     full_db=db(diff),crop_db=db(diff[:,8:-8,8:-8]))
    return dict(eligible=n,detected=int(detected),visible=known.shape[1],scores=data)


def work(route,branch,heads):
    case=SRC/"cases"/f"{route}-{branch}";d=take(case)
    predictions=pred(d,heads)
    truth,xyz,rr=truth_path(d)
    methods={"S":subposes(predictions["S"]),"C":subposes(predictions["preview60"]),"ideal":truth}
    rays={k:projected_pixels(v,1.) for k,v in methods.items()}
    geo={k:[spatial_errors(a,b) for a,b in zip(rays[k],rays["ideal"])] for k in ("S","C")}
    vision=case/"vision"
    stages=read(vision/"photon-stages.json")["frames"]
    seed=read(vision/"controller.json")["seed"]
    view=Renderer.from_pose(xyz[0],rr[0],seed,True)
    with np.load(vision/"frames.npz") as z:
        np.testing.assert_allclose(z["origin"][IDS],xyz,rtol=0,atol=1e-7)
        np.testing.assert_allclose(z["rotation"][IDS],rr,rtol=0,atol=1e-7)
    with np.load(vision/"photon-rgb.npz") as z:
        raw=z["noisy_rgb"][IDS];native=z["enhanced_rgb"][IDS]
    images={k:[] for k in ARMS}; sharp=[];depth=[];perf=[];ordered_sum=None;reversed_sum=None
    if route.endswith('01') and branch=='positive':
        pose0=xyz[0]; basis=rr[0]; ordered_sum=np.zeros_like(raw[0],dtype=np.float64); reversed_sum=ordered_sum.copy()
        for group,array in ((truth[0],ordered_sum),(truth[0][::-1],reversed_sum)):
            for s in group:
                view.paint(pose0+basis@s[:3],basis@Rotation.from_rotvec(s[3:]).as_matrix());array+=view.linear
        # These are arrays of binary32 contributions added in binary64.
        np.testing.assert_array_equal(ordered_sum,reversed_sum)
        assert digest(to_uint8(ordered_sum/24))==stages[IDS[0]]["integrated_rgb_sha256"]
    for j,i in enumerate(IDS):
        st=stages[i];assert st["frame_id"]==i and st["exposure_ms"]==8
        assert digest(raw[j])==st["noisy_rgb_sha256"] and digest(native[j])==st["enhanced_rgb_sha256"]
        view.paint(xyz[j],rr[j]); sharp.append(to_uint8(view.linear));depth.append(view.depth.copy())
        assert np.isfinite(depth[-1]).all() and np.all(depth[-1]>0)
        z=depth[-1][np.minimum(YS,HEIGHT-1),np.minimum(XS,WIDTH-1)]
        clean=filter_rgb(raw[j],1000,8)
        for k,v in (("raw",raw[j]),("native_S",native[j]),("filter",clean)):images[k].append(v)
        for k,paths in methods.items():
            start=time.perf_counter_ns(); fields=moment_map(paths[j],z if k=="ideal" else 1.5)
            middle=time.perf_counter_ns(); out=restore(clean,fields);end=time.perf_counter_ns()
            images["moment_"+k].append(out)
            if k=="C":perf.append(dict(map_ms=(middle-start)*1e-6,apply_ms=(end-middle)*1e-6))
    return dict(route=route,branch=branch,geometry=geo,quality=score_images(np.stack(sharp),np.stack(depth),xyz,rr,images),
                timings=perf,live_sha_pairs=len(IDS),reverse_integral_reproduced=ordered_sum is not None)


def summarize(rows):
    out={}
    for win,sel in (("frame36",[0]),("all_12",list(range(12)))):
        states=[]
        for name in sorted(set(r["route"] for r in rows)):
            trio=[r for r in rows if r["route"]==name];assert len(trio)==3
            states.append({mode:{k:float(np.sqrt(np.mean([r["geometry"][mode][i][k] for r in trio for i in sel]))) for k in
                                ("psf_w2","ordered","centroid")} for mode in ("S","C")})
        out[win]={"route_results":states,**{mode:{k:float(np.mean([s[mode][k] for s in states])) for k in states[0][mode]} for mode in ("S","C")}}
    invalid=[r["route"]+"-"+r["branch"] for r in rows if not r["quality"]["eligible"]]
    complete=[r for r in rows if r["quality"]["eligible"]]
    scores={arm:{m:float(np.mean([r["quality"]["scores"][arm][m] for r in complete])) for m in ("epe","retention","full_db","crop_db")} for arm in ARMS}
    candidate=scores["moment_C"]
    gates={}
    for comp in ("native_S","moment_S"):
        v=scores[comp];gates[comp]=dict(gain=v["epe"]-candidate["epe"],retention=candidate["retention"]-v["retention"],
                                        crop_db=candidate["crop_db"]-v["crop_db"],full_db=candidate["full_db"]-v["full_db"])
    return dict(geometry=out,scores=scores,invalid=invalid,live_sha_pairs=sum(r["live_sha_pairs"] for r in rows),
        eligible=sum(r["quality"]["eligible"] for r in rows), timings_ms={k:float(np.quantile([p[k] for r in rows for p in r["timings"]],.95)) for k in ("map_ms","apply_ms")},
        contrasts=gates, qualify=not invalid and all(v["gain"]>=.020 and v["retention"]>=-.03 and min(v["crop_db"],v["full_db"])>=-.10 for v in gates.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--self-check",action="store_true");parser.add_argument("--shard",type=int)
    parser.add_argument("--summarize",action="store_true");args=parser.parse_args();cv2.setNumThreads(1)
    os.sched_setaffinity(0,{(24+args.shard) if args.shard is not None else 24})
    selfcheck()
    if args.self_check: print("Identity, signed shift and order-invariant kernel verified");sys.exit(0)
    if args.summarize:
        rows=[read(p) for p in sorted((ROOT/"scores").glob("*.json"))];assert len(rows)==36
        (ROOT/"results.json").write_text(json.dumps(summarize(rows),indent=2,allow_nan=False)+"\n");sys.exit(0)
    heads={}
    for mode in ("issued","preview60"):
        with np.load(PRE/f"head-{mode}.npz") as w: heads[mode]=dict(w)
    order=read(SRC/"design.json")["order"]
    for idx,(r,b) in enumerate(order):
        if idx%4!=args.shard:continue
        path=ROOT/"scores"/f"{r}-{b}.json"
        if path.exists():continue
        rec=work(r,b,heads);temp=path.with_suffix(".tmp");temp.write_text(json.dumps(rec,allow_nan=False)+"\n");temp.replace(path)
        print(r,b,rec["quality"]["eligible"],flush=True)
