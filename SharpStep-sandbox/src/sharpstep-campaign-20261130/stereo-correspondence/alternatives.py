"""Same-budget classical stereo controls separating candidate density, source and image quotas."""
import os,sys,time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from rigstudy import HERE,BASE,SOURCE,RIG,geometry,initialize,read,write,design,neural
from frontend import grid,disparity,grid_points,track,solve,combine

def extra_from(left,right,uv,a,b):
    if not len(uv):return np.empty((0,3)),uv
    x,y=np.rint(uv).astype(int).T
    d=a[y,x];xr=np.rint(x-d).astype(int).clip(0,383)
    keep=(d>=1.5)&(d<=55.2)&(abs(b[y,xr]-d)<=1.)
    uv=uv[keep];d=d[keep]
    if not len(uv):return np.empty((0,3)),uv
    seed=uv.copy();seed[:,0]-=d
    xy,ok,_=cv2.calcOpticalFlowPyrLK(left,right,uv[:,None],seed[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**geometry.LK)
    back,bok,_=cv2.calcOpticalFlowPyrLK(right,left,xy,uv[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**geometry.LK)
    right_uv=xy[:,0];disp=uv[:,0]-right_uv[:,0]
    k=ok.ravel().astype(bool)&bok.ravel().astype(bool)&(np.linalg.norm(back[:,0]-uv,axis=1)<=.8)
    k&=(np.linalg.norm(right_uv-seed,axis=1)<=2.)&(abs(uv[:,1]-right_uv[:,1])<=1.)&(disp>=1.5)&(disp<=55.2)
    return geometry.triangulate(uv[k],right_uv[k],RIG['P']) if k.any() else (np.empty((0,3)),uv[:0])

def union(base,more):
    x,u=base;y,v=more
    if len(u) and len(v):
        add=cKDTree(u).query(v,k=1)[0]>=3.5;y,v=y[add],v[add]
    return np.vstack((x,y)),np.vstack((u,v))

def cap(pool):
    xyz,uv=pool;cell=np.floor(uv/[64.,54.]).astype(int).clip([0,0],[5,3]);idx=cell[:,0]+6*cell[:,1]
    take=np.concatenate([np.flatnonzero(idx==s)[:28] for s in range(24)])
    return xyz[take],uv[take]

def proposals(left,right):
    orb=initialize(left,right);a,b=disparity(left,right)
    tile=extra_from(left,right,grid_points(left),a,b)
    feat=cv2.goodFeaturesToTrack(left,maxCorners=672,qualityLevel=.014,minDistance=4,blockSize=5)
    ordinary=np.empty((0,2),'f4') if feat is None else feat[:,0]
    global_=extra_from(left,right,ordinary,a,b)
    pool=union(orb,tile);chosen=cap(pool)
    response=cv2.cornerMinEigenVal(left,5)
    x,y=np.rint(pool[1]).astype(int).T
    order=np.argsort(-response[y,x],kind='stable')[:len(chosen[0])]
    return dict(orb=orb,orb_cap=cap(orb),tile_pure=tile,global_pure=global_,global_all=union(orb,global_),
          tile_all=pool,tile_top=(pool[0][order],pool[1][order]),registered=chosen)

def cases(seq,right,ref):
    anchor=[proposals(seq[j],r) for j,r in zip((0,5),right)]
    result={}
    for name in anchor[0]:
        x,u=anchor[0][name];y,v=anchor[1][name]
        h,_=track(seq,u,'lk');middle,_=track(seq[5:],v,'lk')
        direct=solve(x,h[-1]);a=solve(x,h[5]);b=solve(y,middle[-1]);ch=combine(a,b)
        obs=ch if ch['ok'] else direct
        err=None
        if obs['ok']:
            ang=(Rotation.from_rotvec(ref['rot']).inv()*Rotation.from_rotvec(obs['orientation'])).magnitude()
            err=[float(np.rad2deg(ang)),float(1000*np.linalg.norm(ref['trans']-np.array(obs['translation'])))]
        cells=np.floor(u/[128.,72.]).astype(int).clip(0,2)
        result[name]=dict(ok=bool(obs['ok']),errors=err,initial=len(u),middle=len(v),initial_cells=len(np.unique(cells,axis=0)),
             direct_end=int(h[-1][1].sum()),direct_coverage=direct['occupancy'],source='chain' if ch['ok'] else 'direct' if direct['ok'] else 'failed')
    return result

def lane(job):
    i,stage=job;os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1)
    for spec in design(stage)[i::3]:
        key=spec['clip_id'];source=HERE/'observations'/stage/key;dest=HERE/'spatial'/stage/key
        while not (source/'complete.json').is_file():time.sleep(.5)
        wins=read(source/'complete.json')['windows']
        for start in wins:
            target=dest/f'{start}.json'
            if target.is_file():continue
            reference=read(source/f'{start}-reference.json');reference['trans']=np.array(reference['trans'])
            with np.load(source/f'{start}.npz') as z:v=cases(z['20-single'],z['20-single_right'],reference)
            primary=HERE/'scores'/stage/key/f'{start}.json'
            while not primary.is_file():time.sleep(.5)
            canonical=read(primary)['est']['20-single/grid/lk/chain']
            assert canonical['ok']==v['registered']['ok']
            if canonical['ok']:np.testing.assert_allclose(canonical['errors'],v['registered']['errors'],atol=1e-7,rtol=0)
            write(target,v)
        write(dest/'complete.json',dict(clip=key,windows=wins))
def summary(stage):
    data=[];raw=[]
    for s in design(stage):
        dest=HERE/'spatial'/stage/s['clip_id'];wins=read(dest/'complete.json')['windows']
        d={w:read(dest/f'{w}.json') for w in wins};data.append(d);raw.extend(d.values())
    names=list(raw[0]);caps=[15.,250.]
    arr={k:np.array([np.mean([np.r_[np.minimum(d[w][k]['errors'],caps),1.] if w in d and d[w][k]['ok'] else [15.,250.,0.] for w in (38,98)],axis=0) for d in data]) for k in names}
    rng=np.random.default_rng(981636);n=len(data);weight=rng.multinomial(n,[1/n]*n,size=20000)/n
    table={k:dict(mean=v.mean(0).tolist(),valid=sum(w[k]['ok'] for w in raw),median_init=float(np.median([w[k]['initial'] for w in raw]))) for k,v in arr.items()}
    pairs={}
    for name,group in [(k,[k]) for k in names]+[('strong_global',['global_pure','global_all']),('without_quota',['global_pure','global_all','tile_all','tile_top'])]:
        m=[]
        for j in range(3):
            delta=np.stack([(-1 if j==2 else 1)*(arr[k][:,j]-arr['registered'][:,j]) for k in group],axis=1);av=delta.mean(0)
            m.append(dict(control=group[int(av.argmin())],gain=float(av.min()),ci=np.quantile((weight@delta).min(1),[.025,.975]).tolist()))
        pairs[name]=m
    write(HERE/(stage+'-spatial.json'),dict(absolute=table,paired=pairs))
if __name__=='__main__':
    stage=sys.argv[1]
    with ProcessPoolExecutor(3) as pool:list(pool.map(lane,[(i,stage) for i in range(3)]))
    summary(stage)
