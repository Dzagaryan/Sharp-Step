"""Metric stereo initialization and 6DoF PnP from the two rectified physical cameras."""
import os,sys,time,importlib.util
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from source import HERE,OLD,SIM,data,rig,read,write

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
geo=module('independent_physical_stereo_kernel',OLD/'physical-pose/geometry.py')
# The native simulator file includes other historical module imports; use only these identical pure functions.
import ast
def port(path,names):
    root=ast.parse(path.read_text());scope=dict(cv2=cv2,np=np,geometry=geo,cKDTree=cKDTree,
        SIZE=np.array([384,216]),timer=lambda:time.perf_counter_ns()/1e6,Rotation=Rot)
    nodes=[n for n in root.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert set(n.name for n in nodes)==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return [scope[n] for n in names]
grid_points,track,combine=port(SIM/'frontend.py',['grid_points','track','combine'])
union,cap=port(SIM/'alternatives.py',['union','cap'])
def banks(left,right,cal,use="all"):
    orb=geo.landmarks(left,right,cal)
    if use=="orb":return orb
    matcher=cv2.StereoSGBM_create(0,160,3,72,288,1,31,8,30,2,cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    def field(a,b):
        a=cv2.copyMakeBorder(a,0,0,160,0,cv2.BORDER_REPLICATE);b=cv2.copyMakeBorder(b,0,0,160,0,cv2.BORDER_REPLICATE)
        return matcher.compute(a,b)[:,160:].astype('f4')/16.
    dl=field(left,right);dr=field(np.fliplr(right),np.fliplr(left))[:,::-1]
    def extra(uv):
        if not len(uv):return np.empty((0,3)),uv
        x,y=np.rint(uv).astype(int).T;d=dl[y,x];xr=np.rint(x-d).astype(int).clip(0,left.shape[1]-1)
        good=(d>=1.5)&(d<=160)&(np.abs(dr[y,xr]-d)<=1.)
        uv=uv[good];d=d[good]
        if not len(uv):return np.empty((0,3)),uv
        seed=uv.copy();seed[:,0]-=d
        nxt,ok,_=cv2.calcOpticalFlowPyrLK(left,right,uv[:,None],seed[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**geo.LK)
        back,bok,_=cv2.calcOpticalFlowPyrLK(right,left,nxt,uv[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**geo.LK)
        v=nxt[:,0];disp=uv[:,0]-v[:,0];good=ok.ravel().astype(bool)&bok.ravel().astype(bool)
        good&=(np.linalg.norm(back[:,0]-uv,axis=1)<=.8)&(np.linalg.norm(v-seed,axis=1)<=2.)
        good&=(np.abs(uv[:,1]-v[:,1])<=1.)&(disp>=1.5)&(disp<=160)
        return geo.triangulate(uv[good],v[good],cal['P']) if good.any() else (np.empty((0,3)),uv[:0])
    if use=="grid":return cap(union(orb,extra(grid_points(left))))
    g=cv2.goodFeaturesToTrack(left,maxCorners=672,qualityLevel=.014,minDistance=4,blockSize=5)
    glob=extra(np.empty((0,2),'f4') if g is None else g[:,0])
    if use=="global_all":return union(orb,glob)
    tile=extra(grid_points(left));pool=union(orb,tile)
    return dict(orb=orb,global_pure=glob,global_all=union(orb,glob),grid=cap(pool),tile_pure=tile,tile_all=pool)

def six(x,u,cal):
    k=cal['K'][0];o=geo.pnp(x,u,k,cal['size'])
    if o['ok']:
        cv2.setRNGSeed(7123);ok,r,t,idx=cv2.solvePnPRansac(x,u.astype('f8'),k,None,iterationsCount=150,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        assert ok and len(idx)==o['inliers'];ii=idx.ravel();r,t=cv2.solvePnPRefineLM(x[ii],u[ii].astype('f8'),k,None,r,t)
        a=Rot.from_rotvec(r.ravel()).inv();np.testing.assert_allclose(a.as_rotvec(),o['orientation'],atol=1e-10,rtol=0)
        o['translation']=(-a.apply(t.ravel())).tolist()
    return o

def case(left,right,cal):
    t=time.perf_counter();a,b=[banks(left[i],r,cal) for i,r in zip((0,5),right)];out={}
    for name in a:
        x,u=a[name];y,v=b[name];h,_=track(left,u,'lk');m,_=track(left[5:],v,'lk');reverse,_=track(left[5::-1],v,'lk')
        def fit(X,obs):
            p,mask=obs;return six(X[mask],p[mask],cal)
        direct=fit(x,h[-1]);first=fit(x,h[5]);second=fit(y,m[-1]);rev=fit(y,reverse[-1]);chain=combine(first,second);close=combine(first,rev)
        merged={'ok':False,'reason':'mid_failed'}
        if first['ok']:
            u0,ok0=h[-1];u1,ok1=m[-1];p0,x0=u0[ok0],x[ok0];p1,x1=u1[ok1],y[ok1]
            if len(p0) and len(p1):
                keep=cKDTree(p0).query(p1)[0]>=3.;p1,x1=p1[keep],x1[keep]
            if len(x1):x1=Rot.from_rotvec(first['orientation']).apply(x1)+first['translation']
            merged=six(np.vstack([x0,x1]),np.vstack([p0,p1]),cal)
        def fallback(k,other):return dict(k,selected='first_choice') if k['ok'] else dict(other,selected='second_choice')
        cells=np.floor(u/[128.,72.]).astype(int).clip(0,2)
        out[name]=dict(est=dict(direct=direct,chain=fallback(chain,direct),merge=fallback(merged,fallback(direct,chain)),rescue=fallback(direct,chain)),initial=len(x),mid=len(y),
          occupied_initial=len(np.unique(cells,axis=0)),median_depth_m=float(np.median(x[:,2])) if len(x) else None,
          end_tracks=int(h[-1][1].sum()),stage=dict(first=first,second=second,reverse=rev,closure=close))
    return dict(methods=out,all_variants_elapsed_s=time.perf_counter()-t)

def check(cal):
    rng=np.random.default_rng(241773);z=rng.uniform(2,10,300);u=rng.uniform([15,15],[369,201],size=(300,2));K=cal['K'][0]
    x=(np.c_[u,np.ones(len(u))]@np.linalg.inv(K).T)*z[:,None];p0,p1=cal['P'];center=[.022,.015,.074];rot=Rot.from_euler('xyz',[1,-3,.7],degrees=True)
    r=np.c_[x,np.ones(len(x))]@p1.T;r=r[:,:2]/r[:,2:];x0,u0=geo.triangulate(u,r,cal['P']);assert len(x0)==len(u)
    ep=rot.inv().apply(x0-center)@K.T;truth=six(x0,ep[:,:2]/ep[:,2:],cal)
    assert truth['ok'];err=[np.linalg.norm(x0-x,axis=1).max(),np.linalg.norm(truth['translation']-np.asarray(center)),(rot.inv()*Rot.from_rotvec(truth['orientation'])).magnitude()]
    assert max(err)<1e-7;return dict(max_xyz_error_m=err[0],center_error_m=err[1],orientation_error_rad=err[2],baseline_m=cal['baseline'])

def lane(args):
    i,items=args;os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1);cals={r:rig(data(r)) for r in ('short','long')}
    for ride,w in items:
        k=w['id'];target=HERE/'records'/ride/(k+'.json');src=HERE/'images'/ride/(k+'.npz')
        if target.exists():continue
        while not src.exists():time.sleep(.4)
        with np.load(src) as z:
            np.testing.assert_array_equal(z['left_ids'],w['left']);np.testing.assert_array_equal(z['right_ids'],w['right']);o=case(z['left'],z['right'],cals[ride])
        write(target,o);print(ride,k,flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1);write(HERE/'geometry-check.json',{r:check(rig(data(r))) for r in ('short','long')})
    d=read(HERE/'design.json');items=[(r,w) for r in d for w in d[r]['windows']]
    with ProcessPoolExecutor(3,mp_context=get_context('spawn')) as ex:list(ex.map(lane,[(i,items[i::3]) for i in range(3)]))
