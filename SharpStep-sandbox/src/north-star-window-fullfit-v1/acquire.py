"""Render a route once, retain grayscale arrays in memory, store metrics and overlap QA."""
import argparse
from pathlib import Path
import sys
import time
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
STAND=RUNS.parent
OLD=RUNS/'north-star-window-learned-v1'
sys.path[:0]=[str(OLD),str(RUNS/'north-star-window-bound-v1'),str(STAND/'restoration'),str(STAND/'control_gs'),str(STAND),str(RUNS/'north-star-wall-clock-v1'),str(RUNS/'north-star-collider-scene-dev-v1')]
from shared import MASKS,read,save,features
from bound import scores
from gather_launcher import load
from render import Renderer,to_uint8,quadrature
from scene_v2 import textures
from tile_noise import TileNoise
from photon_restore import filter_rgb
from evaluate_feature_tracks import reference_tracks,follow_tracks
cv2.setNumThreads(1)
SOURCE=RUNS/'go2-gs-corpus-v1'
HIST=RUNS/'north-star-window-train-v1'
COV=RUNS/'north-star-window-train-coverage-v1'
KEYS=('sharp','raw2','raw8','photon2','photon8')


def to_gray(a):return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)


def measurements(gray,ps,deps,pos,rot,idx):
    sharp=list(gray['sharp'][idx]); geo,count,_=reference_tracks(sharp[0],deps[idx],pos[idx],rot[idx],max_depth=1.)
    ok=follow_tracks(sharp,geo,2.)[0][-1] if geo.shape[1] else np.empty(0,bool)
    finite={};ref={}
    for typ in ('raw','photon'):
        seq=[list(gray[typ+k][idx]) for k in ('2','8')]
        psn=np.stack([ps[typ+k][idx] for k in ('2','8')])
        maskset=MASKS if typ=='photon' else ['0'*12,'1'*12]
        output={m:scores(seq,geo,ok,psn,m) for m in maskset}
        for m,k in [('0'*12,'2'),('1'*12,'8')]:ref[typ+k]=output[m]
        if typ=='photon':finite=output
    return dict(detected=int(count),geometric=int(geo.shape[1]),eligible=int(ok.sum()),finite=finite,reference=ref)


def store_frame(frame,rawout,sharp,gray,ps):
    gray['sharp'][frame]=to_gray(sharp)
    for k,image in rawout.items():
        gray[k][frame]=to_gray(image)
        err=(image.astype('f4')-sharp)**2
        ps[k][frame]=[10*np.log10(255**2/z.mean(dtype='f8')) for z in (err,err[8:-8,8:-8])]


def emit_frame(view,camera,frame,sharp):
    out={}
    for ms in (2,8):
        timeline,_=quadrature(np.array([view.centers[frame]]),ms,24)
        total=np.zeros_like(view.linear,dtype='f8')
        for subp,sr in zip(*view.poses(timeline[0])):
            view.paint(subp,sr);total+=view.linear
        camera.prepare(frame,ms);raw=camera.acquire(total/24,frame,ms)
        out['raw'+str(ms)]=raw
        out['photon'+str(ms)]=filter_rgb(raw,1000,ms)
    return out


def one(spec):
    key=spec['clip'];seed=spec['scene_seed'];path=SOURCE/'motion'/(key+'.npz')
    old=read(OLD/'train-scores'/(key+'.json'))
    with np.load(HIST/'cases'/(key+'.npz')) as z:
        ids=z['frame_id']; refimgs={k:z[k] for k in KEYS}
    overlap={int(f):j for j,f in enumerate(ids)}
    view=Renderer(path,seed,True);view.call=load();view.atlas=textures(seed)
    p,r=view.poses(view.centers)
    with np.load(SOURCE/'frames'/(key+'.npz')) as f:dep=f['depth_z_m']
    n=max(144,max(overlap)+1); shape=(n,216,384)
    gray={k:np.empty(shape,dtype='u1') for k in KEYS}
    ps={k:np.empty((n,2),dtype='f8') for k in KEYS if k!='sharp'}
    cam=TileNoise(seed,1000,'serial',pin=False)
    for i in range(n):
        view.paint(p[i],r[i]);sharp=to_uint8(view.linear.astype('f8'))
        np.testing.assert_array_equal(dep[i],view.depth)
        rawout=emit_frame(view,cam,i,sharp)
        if i in overlap:
            j=overlap[i];np.testing.assert_array_equal(sharp,refimgs['sharp'][j])
            for k,a in rawout.items():np.testing.assert_array_equal(a,refimgs[k][j])
        store_frame(i,rawout,sharp,gray,ps)
    cam.close()
    def window(start):return measurements(gray,ps,dep,p,r,slice(start,start+12))
    legacy=window(int(ids[0]))
    for k in ('detected','geometric','eligible','finite','reference'):
        assert legacy[k]==old[k],(key,k)
    covered=read(COV/'cases'/(key+'.json'))['windows'];rows=[]
    for w,c in zip(spec['windows'],covered,strict=True):
        i=w['start'];metric=window(i)
        assert c['start']==i and c['neutral']['eligible']==metric['eligible']
        feat=features(path,view.centers[i]) if i>0 else dict(center=float(view.centers[i]),cutoff=-.005,vector=None,cold=True)
        rows.append(dict(case=f'{key}-{i:03d}',group=key,start=i,features=feat,**metric))
    return dict(route=key,legacy_metrics_exact=True,legacy_rgb_frames_exact=len(ids),data=rows,rendered_centers=n)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('shard',type=int);parser.add_argument('workers',type=int);args=parser.parse_args()
    (HERE/'train-by-route').mkdir(exist_ok=True)
    for spec in read(COV/'schedule.json')['cases'][args.shard::args.workers]:
        dest=HERE/'train-by-route'/(spec['clip']+'.json')
        if dest.exists():continue
        result=one(spec);tmp=dest.with_suffix('.partial');save(tmp,result);tmp.replace(dest)
