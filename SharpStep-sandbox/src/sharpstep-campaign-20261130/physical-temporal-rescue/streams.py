import json,sys,tarfile,time
from pathlib import Path
from functools import lru_cache
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from register import HERE,PRE
from modules import OLD,ev,geo
from source_rgb import nearest,read as read_rgb,ride_info
from restored_inputs import sequence,attitude
from anymal_pose import CACHE,SPEC,read,frame

@lru_cache(maxsize=4)
def any_source(tag):
    ca,cam=read(CACHE/tag,'hdr_front',['timestamp','sequence_id']);_,imu=read(CACHE/tag,'anymal_imu',['timestamp','ang_vel'])
    sa,ext=read(CACHE/tag,'stim320_imu',['timestamp','ang_vel'])
    origin=cam['timestamp'][0];K=np.array(ca['camera_info']['K']).reshape(3,3).astype(float);K[:2]/=4;K[:2,2]-=.375
    X,Y=cv2.fisheye.initUndistortRectifyMap(K,np.array(ca['camera_info']['D']),np.eye(3),K,(480,320),cv2.CV_32FC1)
    X=X[52:268,48:432].copy();Y=Y[52:268,48:432].copy();row=np.rint(4*Y+1.5).astype(int)
    K=K.copy();K[0,2]-=48;K[1,2]-=52
    axes=np.array(json.loads((HERE.parent/'anymal-target-at-time/calibration.json').read_text())['body_to_camera'])
    return dict(t=cam['timestamp']-origin,seq=cam['sequence_id'],clock=imu['timestamp']-origin,w=imu['ang_vel']@axes.T,
                st=ext['timestamp']-origin,sw=(frame(ca)*frame(sa).inv()).apply(ext['ang_vel']),K=[K],row=row,X=X,Y=Y)

def get_data(src,line):
    ids=np.array(line['ids']);n=len(ids)
    cuts=np.rint(np.linspace(0,n-1,4)).astype(int)
    if src in ('calibration','holdout'):
        from modules import data
        d,_,r,small,crop=ride_info(src);lt=d['left_t'];rt=d['right_t']
        l=np.r_[nearest(lt,lt[ids[0]]-np.arange(3,0,-1)/30),ids]
        # True right camera observations near each reinitialization and three causal predecessors.
        ros={int(c):nearest(rt,lt[l[c:c+4]]) for c in cuts[:-1]}
        union=np.unique(np.concatenate(list(ros.values())))
        old=data.CACHE/('short' if src=='calibration' else 'long')
        L=read_rgb(old/'img_left.mp4',l,r,0,crop)
        R=read_rgb(old/'img_right.mp4',union,r,1,crop)
        refs={s:geo.integral(d,lt[ids[0]]+s,lt[ids[-1]]+s,r['axes'][0]) for s in [-.005,0.,.005]}
        if src=='calibration':
            from octo import lidar_ref
            ss,rot=lidar_ref(r);v=ss(lt[ids[[0,-1]]])*rot;refs['lidar']=v[0].inv()*v[1]
        return dict(L=L,R={int(c):R[np.searchsorted(union,a)] for c,a in ros.items()},tl=lt[l],
            tr={int(c):rt[a] for c,a in ros.items()},clock=d['imu_t'],w=[d['gyro']@ax.T for ax in r['axes']],
            row=None,ms=8,K=small['K'],rig=small,ref=refs,cuts=cuts)
    m=any_source(src);t=m['t'];l=np.r_[ids[0]-np.arange(3,0,-1),ids]
    assert np.all(np.diff(m['seq'][l])==1)
    L=[]
    with tarfile.open(CACHE/src/'hdr_frames.tar') as tar:
        for j in l:
            blob=tar.extractfile(f'hdr_front/{j:06d}.jpeg').read()
            img=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_COLOR)
            small=cv2.resize(img,(480,320),interpolation=cv2.INTER_AREA)
            L.append(cv2.cvtColor(cv2.remap(small,m['X'],m['Y'],cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB))
    refs={}
    for sh in [-.005,0.,.005]:
        rr=attitude(m['st'],m['sw'],t[ids[[0,-1]]]+sh);refs[sh]=rr[0].inv()*rr[1]
    return dict(L=np.stack(L),R={},tl=t[l],tr={},clock=m['clock'],w=[m['w']],K=m['K'],ms=11,rig=None,
                row=m['row'],ref=refs,cuts=cuts)

class Images:
    def __init__(self,win,kind,bank):
        self.win=win;self.kind=kind;self.bank=bank;self.right={};self.left=None
        self.clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)) if kind=='clahe' else None
    def process(self,img,ts,side):
        if self.kind=='network':
            arr=sequence(img,ts,self.win['clock'],self.win['w'][side],self.win['K'][side],1000,self.win['ms'],
                         self.bank,self.win['row'])['task'][3:]
        else:arr=img[3:]
        gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in arr]
        return [self.clahe.apply(v) for v in gray] if self.clahe else gray
    def get_left(self):
        if self.left is None:self.left=self.process(self.win['L'],self.win['tl'],0)
        return self.left
    def get_right(self,c):
        if c not in self.right:self.right[c]=self.process(self.win['R'][c],self.win['tr'][c],1)[0]
        return self.right[c]
