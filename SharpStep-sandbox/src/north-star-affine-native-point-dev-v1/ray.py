"""Непрерывный геометрический контроль видимости и точного материального XYZ."""
import numpy as np
from surface import Geometry
class Ray(Geometry):
    def anchor(self,t,xy):
        a=super().anchor(t,xy);assert np.array_equal(np.asarray(xy),np.rint(xy)) # no subpixel refinement in the working initializer
        p,q=self.paint(t);ray=q@np.array([1.,-(xy[0]-self.cx)/self.f,-(xy[1]-self.cy)/self.f])
        xyz=np.array(a['xyz']);mat=a['material'];extent=self.view.boxes[mat-3] if mat in (4,5) else self.view.bounds
        delta=abs(np.r_[xyz,xyz]-extent)
        side=int(np.argmin(delta));axis=side%3
        denom=ray[axis]
        if abs(denom)<1e-12:return dict(a,exact_valid=False)
        depth=(extent[side]-p[axis])/denom;exact=p+ray*depth
        valid=bool(depth>0 and all(exact>=extent[:3]-1e-6) and all(exact<=extent[3:]+1e-6) and np.linalg.norm(xyz-exact)<=.0001)
        a.update(exact_valid=valid,face_axis=axis,face_coord_m=float(extent[side]),exact_xyz=exact.tolist(),ray_intersection_difference_um=1e6*float(np.linalg.norm(xyz-exact)))
        return a
    def at(self,t,anchor):
        p,q=self.paint(t);point=np.array(anchor['exact_xyz']);direction=point-p;local=q.T@direction
        if local[0]<=0:return None
        xy=np.array([self.cx-self.f*local[1]/local[0],self.cy-self.f*local[2]/local[0]])
        if not (0<=xy[0]<=383 and 0<=xy[1]<=215):return None
        # Finite renderer room bounds and three analytic boxes, including current measured moving occluder.
        # Ray parameter 1 is the named material intersection.
        nz=np.where(abs(direction)>1e-14,direction,1e-14)
        far=np.maximum((self.view.bounds[:3]-p)/nz,(self.view.bounds[3:]-p)/nz)
        j=int(np.argmin(far));best=far[j];kind=1 if j==2 and direction[2]<0 else (2 if j==0 and direction[0]>0 else 6)
        for i,b in enumerate(self.view.boxes):
            u=(b[:3]-p)/nz;v=(b[3:]-p)/nz
            near=np.minimum(u,v).max();last=np.maximum(u,v).min()
            if 0<near<=last and near<best:best=near;kind=3+i
        if kind!=anchor['material'] or abs(best-1)>.0001:return None
        return xy
