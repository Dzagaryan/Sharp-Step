"""Dense initial rays and causal template transfer on identical, already recorded paths."""
import json,sys,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import numpy as np
import cv2

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'north-star-rgb-point-assignment-dev-v1'))
import measure as old
from point import Consumer
from tracker import PointTracker

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
sel=module('densepoint',H/'selector.py')
rayx=module('full_scene_first_ray',R/'north-star-ready-point-prospective-v1/independent/check.py')
rd=old.rd;wr=old.wr
A=old.A;B=old.B

def anchors(geo,design,case,uv,t0):
    p,q=geo.paint(t0)
    with np.load(case/'physical-target.npz') as z:
        m=np.array([np.interp(t0,z['time_s'],x) for x in z['measured_xyz'].T])
    scene=rd(R/'north-star-collider-scene-dev-v1/design.json')['scene'];faces=rayx.planes(scene,design,m)
    xx=np.stack((np.ones(len(uv)),(geo.cx-uv[:,0])/geo.f,(geo.cy-uv[:,1])/geo.f),axis=1)@q.T
    best=np.full(len(uv),np.inf);ids=np.full(len(uv),-1);face_idx=ids.copy()
    for i,(kind,name,axis,const,lo,hi) in enumerate(faces):
        with np.errstate(divide='ignore',invalid='ignore'):depth=(const-p[axis])/xx[:,axis];world=p+depth[:,None]*xx
        take=(depth>0)&(depth<best)&(world>=lo-1e-9).all(1)&(world<=hi+1e-9).all(1)
        best[take]=depth[take];ids[take]=kind;face_idx[take]=i
    assert np.isfinite(best).all()
    xyz=p+best[:,None]*xx
    u,v=np.rint(uv).astype(int).T;assert np.all((u>=2)&(u<382)&(v>=2)&(v<214))
    gy,gx=np.mgrid[-2:3,-2:3];x=u[:,None]+gx.ravel();y=v[:,None]+gy.ravel()
    depth=geo.view.depth[y,x].astype(float)
    xyz25=p+np.stack([depth,-(x-geo.cx)*depth/geo.f,-(y-geo.cy)*depth/geo.f],axis=2)@q.T
    center=xyz25.mean(1);dif=xyz25-center[:,None];_,sing,V=np.linalg.svd(dif,full_matrices=False)
    normal=V[:,-1];res=abs(np.einsum('nij,nj->ni',dif,normal)).max(1)
    valid=((geo.view.ids[y,x]==ids[:,None]).all(1)&np.isin(ids,[1,2,4,5,6])&(sing[:,1]>1e-4)&(res<=.002)&(abs(normal).max(1)>=.999))
    return xyz,ids,face_idx,valid,best

def trajectory(rgb,uv):
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb]
    c=Consumer(True);c.previous=0;c.initial_frame=0;c.last=uv.astype('f4')
    c.template=cv2.getRectSubPix(gray[0],(23,23),tuple(c.last));c.backend=PointTracker(gray[0],[c.last],True)
    pos=[uv.copy()];linear=[np.eye(2)];origin=np.eye(2);last=origin.copy()
    for i in range(1,len(rgb)):
        row=c.eat(i,rgb[i]);p=row['xy']
        if row['mode']=='recovered':origin=last.copy()
        if p is not None and c.backend is not None:last=c.backend.linear[0]@origin
        pos.append([np.nan,np.nan] if p is None else p);linear.append(last.copy())
    return np.array(pos),np.array(linear)

def result(path,truth,visibility):
    ok=visibility&np.isfinite(path).all(1)
    distance=np.linalg.norm(path-truth,axis=1)
    accurate=ok&(distance<=1.5)
    return dict(correct=int(accurate.sum()),visible=int(visibility.sum()),xy=int(ok.sum()),
                penalty=float(np.where(ok,np.minimum(8.,distance),8.).mean()),prefix=int(np.cumprod(accurate).sum()))

def work(phase,route,arm,onlygeo=False):
    pack=R/('north-star-affine-ready-notify-dev-v1' if phase=='A' else 'north-star-ready-point-prospective-v1')
    case=pack/'cases'/(route+'-'+arm);ds=rd(pack/'design.json');clip=next(v for v in ds['clips'] if v['clip_id']==route)
    with np.load(case/'vision/frames.npz') as z:rgb=z['enhanced'][:60];ts=z['centers_s'][:60]
    gray=cv2.cvtColor(rgb[0],cv2.COLOR_RGB2GRAY);pixels,b=sel.pixels(rgb[0],gray)
    assert b is not None and len(pixels)
    # Last three entries retain explicit old/stable/nominal target definitions.
    d=sel.choose(rgb[0],gray)
    targets=np.concatenate([pixels,[b,d,sel.source.DESIRED]])
    g=old.Ray(ds,clip,case);xyz,ids,faces,qualified,zs=anchors(g,ds,case,targets,ts[0])
    ib,idense,inom=(len(targets)-3,len(targets)-2,len(targets)-1)
    old_query=g.anchor(ts[0],b)
    assert qualified[ib]==bool(old_query['qualified'] and old_query['exact_valid'])
    assert np.linalg.norm(xyz[ib]-old_query['exact_xyz'])<1e-6
    ev=rd(case/'events.json');acts={a['selected']:a for a in ev['acts'] if a['selected'] is not None}
    geom={tag:np.empty((60,len(targets),2)) for tag in ('center','act')}
    visibility={tag:np.zeros((60,len(targets)),bool) for tag in geom}
    for i,t in enumerate(ts):
        for tag,tm in [('center',t),('act',acts[i]['sim'] if i in acts else None)]:
            if tm is None:geom[tag][i]=0;continue
            pos,rot=g.paint(tm);geo,visible=old.visible(pos,rot,g,xyz,ids)
            geom[tag][i]=geo;visibility[tag][i]=visible
    K=len(pixels);v=visibility['act'][:,:K]&qualified[None,:K]
    vc=visibility['center'][:,:K]&qualified[None,:K]
    share_near=np.linalg.norm(xyz[:K]-xyz[ib],axis=1)
    out=dict(route=route,arm=arm,total_pixels=K,qualified=int(qualified[:K].sum()),
        fully_visible_act=int(v.all(0).sum()),max_visible_act=int(v.sum(0).max()),max_visible_centers=int(vc.sum(0).max()),
        visible_at_least_six=int((v.sum(0)>=6).sum()),fully_visible_centers=int(vc.all(0).sum()),
        same_original_world_within_1mm=int((share_near<=.001).sum()),
        choices={},geometry={})
    for j,label in [(ib,'B'),(idense,'D'),(inom,'nominal')]:
        out['geometry'][label]=dict(uv=targets[j].tolist(),xyz=xyz[j].tolist(),material=int(ids[j]),face=int(faces[j]),
            qualified=bool(qualified[j]),depth=float(zs[j]),visible_act=int(visibility['act'][:,j].sum()),strict_visible_act=int(visibility['act'][:,j].sum()*qualified[j]),
            visible_center=int(visibility['center'][:,j].sum()),distance_to_initial_B_m=float(np.linalg.norm(xyz[j]-xyz[ib])),
            same_plane_as_B=bool(faces[j]==faces[ib]),delta_yaw_pitch=abs(sel.source.angles(targets[j])-sel.source.angles(targets[ib])).tolist())
    if onlygeo:return out
    for j,label in [(ib,'B'),(idense,'D')]:
        coords,L=trajectory(rgb,targets[j])
        detail={}
        for ix,k in [(j,'own'),(ib,'B'),(inom,'nominal')]:
            x=coords+np.einsum('nij,j->ni',L,targets[ix]-targets[j])
            detail[k]={tag:result(x,geom[tag][:,ix],visibility[tag][:,ix]&qualified[ix]) for tag in geom}
            detail[k]['central_ray_only']=result(x,geom['act'][:,ix],visibility['act'][:,ix])
        out['choices'][label]=detail
    return out

def jobs(arg):
    phase,names,cpu=arg;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    out=H/'scores'/phase;out.mkdir(parents=True,exist_ok=True)
    for r,a in names:
        wr(out/(r+'-'+a+'.json'),work(phase,r,a))

def run(phase):
    if phase=='geometry':
        wr(H/'geometry-03.json',work('B','prospective-03','ready-affine',True));return
    assert rd(H/'geometry-03.json')['visible_at_least_six']>0
    if phase=='B':assert (H/'development.sha256').exists()
    n=A if phase=='A' else B;ops=[(r,a) for r in n for a in old.ARMS];cpus=[23,25,27,29]
    with ProcessPoolExecutor(len(cpus)) as e:list(e.map(jobs,[(phase,ops[j::len(cpus)],c) for j,c in enumerate(cpus)]))
if __name__=='__main__':run(sys.argv[1])
