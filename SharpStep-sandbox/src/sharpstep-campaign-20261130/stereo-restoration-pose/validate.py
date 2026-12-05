"""Independent analytic camera test and recorded sharp/physical pipeline equivalence."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from common import HERE,SOURCE,geometry,K,RIG,FLU_FROM_OPTICAL,gray,write
from pose import sixdof,initialize,estimate

def project(x):
    uv=x@K.T
    return uv[:,:2]/uv[:,2:]

def test():
    rng=np.random.default_rng(73535)
    xyz=rng.uniform([-2.,-1.3,1.],[2.,1.3,6.],(400,3))
    x,y=project(xyz),project(xyz-[.1,0.,0.])
    ok=((x>[5.,5.])&(x<[378.,210.])&(y>[5.,5.])&(y<[378.,210.])).all(1)
    x,y,xyz=x[ok],y[ok],xyz[ok]
    assert ((x-y)[:,0]>0).all()
    tri,orig=geometry.triangulate(x,y,RIG['P'])
    np.testing.assert_allclose(tri,xyz,atol=1e-11,rtol=0)
    orientation=Rotation.from_euler('xyz',[3.,-4.,1.5],degrees=True);t=np.array([.025,-.045,.14])
    target=project(orientation.inv().apply(xyz-t))
    solved=sixdof(tri,target)
    np.testing.assert_allclose(solved['translation'],t,atol=1e-6,rtol=0)
    err=(orientation.inv()*Rotation.from_rotvec(solved['orientation'])).magnitude()
    assert err<1e-6
    source=SOURCE['dev']/'images/0031/38.npz'
    with np.load(source) as l, np.load(HERE/'captures/dev/0031/38.npz') as r:
        images=gray(l['sharp'][1:]);right=gray(r['sharp'][None])[0]
        real=estimate(images,initialize(images[0],right))
        original=geometry.solve_window(images,right,RIG)
        for k,v in original.items():
            assert real[k]==v,(k,real[k],v)
        truth=r['trans'].tolist()
    write(HERE/'geometry-test.json',dict(analytic_points=len(x),triangulation_max_m=float(abs(tri-xyz).max()),
      analytic_rot_err_rad=float(err),analytic_trans_err_m=float(np.linalg.norm(t-solved['translation'])),
      sharp_dev_0031_38=real,reference_translation_m=truth,exact_physical_geometry_fields=list(original)))
if __name__=='__main__':test()
