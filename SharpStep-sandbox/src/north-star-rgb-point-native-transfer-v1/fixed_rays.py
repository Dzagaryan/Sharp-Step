"""Аналитические лучи, неизменная цель и готовые собственные RGB каждого пути."""
import argparse,json
from pathlib import Path
from unittest.mock import patch
import numpy as np,cv2
from selector_link import point,old_choose
from ray import Ray
from tracker import PointTracker
from geometry_ref import reference
H=Path(__file__).resolve().parent;OLD=H.parent/'north-star-ready-point-prospective-v1'
def read(p):return json.loads(p.read_text())
D=read(OLD/'design.json')
def plane(g,a):
    xyz=np.array(a['exact_xyz']);m=a['material'];b=g.view.boxes[m-3] if m in (3,4,5) else g.view.bounds
    j=int(np.argmin(abs(np.r_[xyz,xyz]-b)));return j%3,float(b[j])
def local_area(g,t,uv,a):
    if uv is None:return False
    qi=np.rint(uv).astype(int)
    if not (2<=qi[0]<=381 and 2<=qi[1]<=213):return False
    s=g.anchor(t,qi);ix,z=plane(g,a)
    return bool(s['qualified'] and s.get('exact_valid') and s['material']==a['material'] and s['face_axis']==ix and abs(s['face_coord_m']-z)<=.001)
def features(rgb,uv):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);p=np.rint(uv).astype(int);mask=np.zeros_like(gray)
    mask[max(11,p[1]-11):min(205,p[1]+12),max(11,p[0]-11):min(373,p[0]+12)]=255
    qq=cv2.goodFeaturesToTrack(gray,40,.01,3,mask=mask,blockSize=5)
    return np.empty((0,2),'f4') if qq is None else qq[:,0].copy()
def basis(src,dst):
    if len(src)<4:return False
    x=src-src.mean(0);y=dst-dst.mean(0)
    x=x/max(.01,np.mean(np.linalg.norm(x,axis=1)));y=y/max(.01,np.mean(np.linalg.norm(y,axis=1)))
    X=np.c_[x,np.ones(len(x))];Z=np.zeros_like(X)
    A=np.r_[np.c_[X,Z,-y[:,0,None]*X],np.c_[Z,X,-y[:,1,None]*X]]
    return np.linalg.matrix_rank(A,tol=1e-5)>=8
def inside(src,uv):
    if len(src)<3:return False
    hull=cv2.convexHull(src.astype('f4'));return cv2.contourArea(hull)>=1. and cv2.pointPolygonTest(hull,tuple(map(float,uv)),False)>=0
def prepare(g,rgb,t,uv,nom):
    a=reference(g) if nom else g.anchor(t,uv)
    if not nom:a['static']=a['material'] in (1,2,4,5,6)
    features_xy=features(rgb,uv);near=[];p,q=g.paint(t);axis,z=plane(g,a)
    initial=g.at(t,a) if a['static'] and 'exact_xyz' in a else None
    init=local_area(g,t,initial,a); depth=float((q.T@(np.asarray(a['exact_xyz'])-p))[0])
    for xy in features_xy:
        v=g.anchor(t,xy);valid=v.get('exact_valid') and v['material']==a['material'] and v['face_axis']==axis and abs(v['face_coord_m']-z)<=.001
        near.append(v if valid and a['static'] else None)
    backend=PointTracker(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),features_xy,affine=True) if len(features_xy) else None
    return a,features_xy,near,init,depth,backend
def run(c,arm):
    name=c['route'];path=OLD/'cases'/(name+'-'+arm);g=Ray(D,c,path)
    with np.load(path/'vision/frames.npz') as v:rgb=v['enhanced'][:60]
    acts={a['selected']:a for a in read(path/'events.json')['acts'] if a['selected'] is not None}
    old=old_choose(rgb[0],cv2.cvtColor(rgb[0],cv2.COLOR_RGB2GRAY));out={}
    for label,uv in [('nominal',np.array([238.3,107.5])),('selected',old)]:
        a,src,same,init,z,tracker=prepare(g,rgb[0],1/60,uv,label=='nominal');rows=[]
        for i in range(60):
            if i==0:dst=src.copy();valid=np.ones(len(src),bool)
            elif tracker is None:dst=src.copy();valid=np.zeros(len(src),bool)
            else:dst,valid,_=tracker.advance(cv2.cvtColor(rgb[i],cv2.COLOR_RGB2GRAY))
            estimated=None
            if inside(src[valid],uv) and basis(src[valid],dst[valid]):
                M,_=cv2.findHomography(src[valid],dst[valid],method=0)
                if M is not None:
                    q=M@np.r_[uv,1.]
                    if abs(q[2])>1e-8 and np.all(np.isfinite(q)):estimated=(q[:2]/q[2]).tolist()
            row=dict(i=i,rgb_xy=estimated)
            for moment,t in [('center',(i+.5)/30),('act',None if i not in acts else acts[i]['sim'])]:
                one={k:False for k in ('center_visible','initial_and_visible','local5_and_visible','both5_and_visible','one_neighbour','four_neighbours','four_enclose','rgb_correct')}
                one.update(yaw_deg=None,rgb_error=None)
                if a.get('static') and 'exact_xyz' in a and t is not None:
                    saved=g.paint(t)
                    with patch.object(g,'paint',lambda _:saved):
                        truth=g.at(t,a);found=[(j,g.at(t,n)) for j,n in enumerate(same) if n is not None]
                        found=[(j,y) for j,y in found if y is not None]
                        if truth is not None:
                            now5=local_area(g,t,truth,a)
                            ins=src[[j for j,_ in found]];dest=np.asarray([y for _,y in found])
                            four=basis(ins,dest);err=None if estimated is None else float(np.linalg.norm(estimated-truth))
                            yaw=float(abs(np.degrees(np.arctan((truth[0]-g.cx)/g.f)-np.arctan((238.3-g.cx)/g.f))))
                            one=dict(center_visible=True,initial_and_visible=bool(init),local5_and_visible=now5,both5_and_visible=bool(now5 and init),one_neighbour=bool(found),four_neighbours=four,four_enclose=bool(four and inside(ins,uv)),yaw_deg=yaw,rgb_error=err,rgb_correct=bool(err is not None and err<=1.5))
                row[moment]=one
            rows.append(row)
        out[label]=dict(starting_xy=uv.tolist(),initial_xyz=a.get('exact_xyz'),material=int(a['material']),depth_m=z,initial_5x5=init,initial_all_features=len(src),initial_same_plane=sum(v is not None for v in same),rows=rows)
    return out
if __name__=='__main__':
    cv2.setNumThreads(1);p=argparse.ArgumentParser();p.add_argument('out');args=p.parse_args()
    result={c['route']:{a:run(c,a) for a in D['arms']} for c in D['clips'] if not c['repeat']}
    Path(args.out).write_text(json.dumps(result,sort_keys=True,allow_nan=False)+'\n')
