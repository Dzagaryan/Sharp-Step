"""Первый физический номинальный луч, независимо от назначения регулятора."""
import numpy as np
def reference(geom):
    p,q=geom.paint(1/60);direction=q@np.array([1.,(geom.cx-238.3)/geom.f,0.])
    safe=np.where(abs(direction)>1e-14,direction,1e-14)
    b=geom.view.bounds
    far=np.maximum((b[:3]-p)/safe,(b[3:]-p)/safe);axis=int(np.argmin(far));t=far[axis]
    mat=1 if axis==2 and direction[2]<0 else 2 if axis==0 and direction[0]>0 else 6
    for i,b in enumerate(geom.view.boxes):
        u=(b[:3]-p)/safe;v=(b[3:]-p)/safe;near=np.minimum(u,v).max();last=np.maximum(u,v).min()
        if 0<near<=last and near<t:t=near;mat=3+i
    return dict(material=int(mat),exact_xyz=(p+t*direction).tolist(),static=bool(mat!=3))
def error(geom,t,ref):
    if not ref['static']:return None
    p=geom.at(t,ref)
    if p is None:return None
    r=np.array([1.,(geom.cx-p[0])/geom.f,(geom.cy-p[1])/geom.f]);r/=np.linalg.norm(r)
    n=np.array([1.,(geom.cx-238.3)/geom.f,0.]);n/=np.linalg.norm(n)
    return [float(abs(np.degrees(np.arctan2(r[1],r[0])-np.arctan2(n[1],n[0])))),float(np.degrees(np.arccos(np.clip(r@n,-1,1))))]
