"""Оценщик геометрии косых плоских граней. Контроллер этот модуль не загружает."""
import numpy as np
from geometry import Geometry as OriginalGeometry
class Geometry(OriginalGeometry):
    def anchor(self,t,xy):
        a=super().anchor(t,xy)
        a['old_depth_test']=a['qualified']
        p,q=self.paint(t);xx,yy=map(int,np.rint(xy));y,x=np.mgrid[yy-2:yy+3,xx-2:xx+3]
        z=self.view.depth[y,x].astype('f8')
        rays=np.stack([z,-(x-self.cx)*z/self.f,-(y-self.cy)*z/self.f],axis=-1).reshape(-1,3)
        points=p+rays@q.T;middle=points.mean(0);_,sing,V=np.linalg.svd(points-middle,full_matrices=False);normal=V[-1]
        residual=float(abs((points-middle)@normal).max())
        material_ok=a['material'] in (1,2,4,5,6) and np.all(self.view.ids[y,x]==a['material'])
        a.update(qualified=bool(material_ok and sing[1]>1e-4 and residual<=.002 and max(abs(normal))>=.999),plane_max_error_m=residual,world_normal=normal.tolist())
        return a
