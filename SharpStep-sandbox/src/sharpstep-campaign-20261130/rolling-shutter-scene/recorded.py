"""Independent measured HDR feature coordinates, fit on disjoint IDs. No reference row used in inference."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys,cv2,json,tarfile
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'physical-task-audit'))
from sensors import CACHE,SPEC,Reference,frame,read
from known import ci
CORES=(10,12,14); MODES=('gs','constant','integrated','reversed')
def corrected(tag):
    ref=Reference(tag)
    ca,_=read(CACHE/tag,'hdr_front',[]);ga,_=read(CACHE/tag,'stim320_imu',[])
    old=ref.axes; axes=frame(ca)*frame(ga).inv();ref.reframe=axes*old.inv()
    return ref
def gray(f,i):
    jpeg=np.frombuffer(f.extractfile(f'hdr_front/{i:06}.jpeg').read(),'u1')
    im=cv2.imdecode(jpeg,cv2.IMREAD_GRAYSCALE)
    assert im.shape==(1280,1920)
    return cv2.resize(im,(480,320),interpolation=cv2.INTER_AREA)
def matched(a,b):
    x=cv2.goodFeaturesToTrack(a,maxCorners=600,minDistance=8,qualityLevel=.01)
    if x is None:return np.empty((0,2)),np.empty((0,2)),0,np.empty(0,int)
    cfg=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,24,.002))
    y,f,_=cv2.calcOpticalFlowPyrLK(a,b,x,None,**cfg)
    back,g,_=cv2.calcOpticalFlowPyrLK(b,a,y,None,**cfg)
    valid=f[:,0].astype(bool)&g[:,0].astype(bool)&(np.linalg.norm(back[:,0]-x[:,0],axis=1)<=1.)
    end=y[:,0]
    valid&=(end[:,0]>=1)&(end[:,0]<479)&(end[:,1]>=1)&(end[:,1]<319)
    return x[valid,0].astype('f8'),end[valid].astype('f8'),len(x),np.flatnonzero(valid)
def normalized(p,ref):
    return cv2.fisheye.undistortPoints(np.ascontiguousarray(p[:,None]),ref.k,ref.d)[:,0]
def to_image(ray,ref):
    return cv2.fisheye.projectPoints(np.ascontiguousarray(ray[:,None]),np.zeros(3),np.zeros(3),ref.k,ref.d)[0][:,0]
def pseudo(q,ref):
    return q*ref.k[[0,1],[0,1]]+ref.k[:2,2]
def rays(q):return np.column_stack((q,np.ones(len(q))))
def rotation_offset(ref,stamp,row,kind):
    dt=np.clip((4*row+1.5-640)*.000025,-.016,.016)
    if kind=='reversed':dt=-dt
    if kind=='constant':
        omega=ref.reframe.apply(np.array([np.interp(stamp,ref.t,x) for x in ref.omega.T]))
        return Rotation.from_rotvec(dt[:,None]*omega)
    relative=ref.at(stamp).inv()*ref.at(stamp+dt)
    return ref.reframe*relative*ref.reframe.inv()
def rectify(points,ref,stamp,kind):
    rays3=rays(normalized(points,ref))
    if kind!='gs':rays3=rotation_offset(ref,stamp,points[:,1],kind).apply(rays3)
    return pseudo(rays3[:,:2]/rays3[:,2:],ref)
def inverse(points,ref,stamp,kind):
    q=rays((points-ref.k[:2,2])/ref.k[[0,1],[0,1]]);ans=to_image(q,ref)
    if kind!='gs':
        for _ in range(5):
            rot=rotation_offset(ref,stamp,ans[:,1],kind)
            ans=to_image(rot.inv().apply(q),ref)
    return ans
def homography(p,h):
    a=rays(p)@h.T
    den=np.where(np.abs(a[:,2])<1e-5,1e-5,a[:,2]);return a[:,:2]/den[:,None]
def estimates(src,dst,u,train,test):
    cv2.setRNGSeed(88752)
    h,ok=cv2.findHomography(src[train],dst[train],cv2.RANSAC,2.,maxIters=600,confidence=.995)
    if h is None:h=np.eye(3)
    center=homography(src[test],h)
    residual=dst[train]-homography(src[train],h)
    size=np.linalg.norm(residual,axis=1).clip(min=1e-8)
    residual*=np.minimum(1.,6/size)[:,None]
    d2=np.square(u[test,None]-u[None,train]).sum(axis=-1)
    weights=np.exp(-.5*(d2-d2.min(axis=1,keepdims=True))/32.**2)
    local=center+(weights@residual)/weights.sum(axis=1,keepdims=True)
    return center,local
def score_pair(ref,t0,t1,x,y,detector_ids):
    rows={};edge=(x[:,1]<80)|(x[:,1]>=240)
    # A true target coordinate is only used for fitting the other fold and error scoring.
    for kind in MODES:
        a=rectify(x,ref,t0,kind);b=rectify(y,ref,t1,kind)
        pred={n:np.zeros_like(x) for n in ('global','local')}
        for parity in (0,1):
            test=np.flatnonzero(detector_ids%2==parity);train=np.flatnonzero(detector_ids%2!=parity)
            for method,v in zip(pred,estimates(a,b,x,train,test)):
                pred[method][test]=inverse(v,ref,t1,kind)
        for head,v in pred.items():
            err=np.minimum(12.,np.linalg.norm(v-y,axis=1))*.4
            assert np.isfinite(err).all()
            rows[kind+'_'+head]={k:float(err[mask].mean()) if mask.any() else None for k,mask in [('all',np.ones(len(x),bool)),('edge',edge),('central',~edge)]}
    return rows
def one(tag):
    dest=HERE/'primary-routes'/f'{tag}.json'
    if dest.exists():return
    ref=corrected(tag);rows=[]
    with tarfile.open(CACHE/tag/'hdr_frames.tar') as f:
        for i in range(101,700,10):
            j=i+1;t0,t1=ref.ts[[i,j]];r=dict(id=i)
            if not(.09<=t1-t0<=.11 and ref.seq[j]==ref.seq[i]+1):r['reason']='camera_gap'
            elif not ref.covered(t0-.016,t1+.016):r['reason']='gyro_gap'
            elif ref.t[np.searchsorted(ref.t,t1+.016)]>t1+.0215:r['reason']='late_gyro'
            else:
                x,y,n,ids=matched(gray(f,i),gray(f,j));r.update(born=n,points=len(x),edge=int(((x[:,1]<80)|(x[:,1]>=240)).sum()))
                if len(x)<24 or min(np.bincount(ids%2,minlength=2))<8:r['reason']='insufficient_tracks'
                else:r['methods']=score_pair(ref,t0,t1,x,y,ids)
            rows.append(r)
    assert len(rows)==60
    dest.write_text(json.dumps(dict(tag=tag,rows=rows),indent=1)+'\n');print(tag,flush=True)
def lane(i):
    os.sched_setaffinity(0,{CORES[i]});cv2.setNumThreads(1)
    for tag in list(SPEC['train']) [i::3]+list(SPEC['holdout'])[i::3]:one(tag)
def aggregate():
    missions={};reject={};counts=dict(born=0,points=0,edge=0)
    for tag in (*SPEC['train'],*SPEC['holdout']):
        rows=json.loads((HERE/'primary-routes'/f'{tag}.json').read_text())['rows']
        for r in rows:
            if 'reason' in r:reject[r['reason']]=reject.get(r['reason'],0)+1
            for name in counts:counts[name]+=r.get(name,0)
        ok=[r for r in rows if 'methods' in r]
        methods=list(ok[0]['methods'])
        avg={m:{reg:float(np.mean([r['methods'][m][reg] for r in ok if r['methods'][m][reg] is not None])) for reg in ('all','edge','central')} for m in methods}
        missions[tag]=dict(windows=len(ok),metrics=avg)
    by={}
    for group,keys in [('all',list(missions)),('development',list(SPEC['train'])),('transfer',list(SPEC['holdout']))]:
        method={}
        for head in ('global','local'):
            for reg in ('all','central','edge'):
                for other in ('gs','constant','reversed'):
                    gains=[missions[k]['metrics'][other+'_'+head][reg]-missions[k]['metrics']['integrated_'+head][reg] for k in keys]
                    method[f'{head}_{reg}_integrated_vs_{other}']={**ci(gains),'wins':int(np.sum(np.array(gains)>0))}
        by[group]=method
    report=dict(counts=counts,rejections=reject,windows=sum(v['windows'] for v in missions.values()),missions=missions,groups=by)
    (HERE/'physical.json').write_text(json.dumps(report,indent=1)+'\n')
    print({k:{n:v[n] for n in ('local_all_integrated_vs_gs','local_all_integrated_vs_constant')} for k,v in by.items()})
if __name__=='__main__':
    assert (HERE/'known.json').is_file()
    if sys.argv[1]=='run':
        with ProcessPoolExecutor(3) as p:list(p.map(lane,range(3)))
    elif sys.argv[1]=='summary':aggregate()
