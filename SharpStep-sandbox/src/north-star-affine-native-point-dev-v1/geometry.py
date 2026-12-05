"""3D-оценщик, работающий вне живого регулятора."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'north-star-moving-target-deadline-dev-v1'),str(H.parents[1]/'control_gs')]
from world import make_view,geometry

class Geometry:
    def __init__(self,d,c,path):
        with np.load(path/'physics/trajectory.npz') as z:self.t=z['time_s'];self.p=z['camera_position_m'][0].astype('f8');self.q=Slerp(self.t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
        with np.load(path/'physical-target.npz') as f:self.xyz=f['measured_xyz']
        self.view=make_view(d,c['scene_seed']);self.view.lens[:2]=d['wide_fx_px']
        self.f=d['wide_fx_px'];self.cx=d['cx_px'];self.cy=d['cy_px'];self.d=d
    def paint(self,t):
        p=np.array([np.interp(t,self.t,x) for x in self.p.T]);q=self.q(t).as_matrix();tar=np.array([np.interp(t,self.t,x) for x in self.xyz.T])
        geometry(self.d,self.view,tar);self.view.paint(p,q);return p,q
    def anchor(self,t,xy):
        p,q=self.paint(t);x,y=map(int,np.rint(xy));material=int(self.view.ids[y,x]);z=float(self.view.depth[y,x])
        patch=self.view.ids[y-2:y+3,x-2:x+3];span=float(np.ptp(self.view.depth[y-2:y+3,x-2:x+3]))
        good=material in [1,2,4,5,6] and np.all(patch==material) and span<=max(.04,.06*z)
        xyz=p+q@np.array([z,-(xy[0]-self.cx)*z/self.f,-(xy[1]-self.cy)*z/self.f])
        return dict(xyz=xyz.tolist(),query=list(xy),material=material,z=z,depth_span_5x5=span,qualified=bool(good))
    def project(self,t,a):
        p,q=self.paint(t);X=q.T@(np.array(a['xyz'])-p)
        if X[0]<=0:return None
        uv=np.array([self.cx-self.f*X[1]/X[0],self.cy-self.f*X[2]/X[0]])
        x,y=np.rint(uv).astype(int)
        if not (0<=x<384 and 0<=y<216):return None
        if self.view.ids[y,x]!=a['material'] or abs(self.view.depth[y,x]-X[0])>max(.02,.02*X[0]):return None
        return uv
