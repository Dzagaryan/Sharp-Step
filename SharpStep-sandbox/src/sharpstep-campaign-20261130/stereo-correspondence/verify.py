"""World-frame composition and fresh midpoint landmark identity on analytic 6DoF poses."""
import numpy as np
from scipy.spatial.transform import Rotation
from rigstudy import HERE,K,sixdof,write
from frontend import merger,combine
def project(p):
    v=p@K.T
    return v[:,:2]/v[:,2:]
def main():
    g=np.random.default_rng(779143);x=g.uniform([-1.7,-1.0,2.],[1.7,1.,5.],(160,3));y=g.uniform([-1.7,-1.0,2.],[1.7,1.,5.],(180,3))
    Rm=Rotation.from_euler('xyz',[4.,-7.,5.],degrees=True);Re=Rotation.from_euler('xyz',[-2.,5.,8.],degrees=True)
    cm=np.array([.15,-.02,.18]);ce=np.array([.09,.08,.31]);target=Re.as_rotvec()
    current_x=project(Re.inv().apply(x-ce));original_mid=project(Rm.inv().apply(x-cm))
    world_y=Rm.apply(y)+cm;current_y=project(Re.inv().apply(world_y-ce))
    a=sixdof(x,original_mid);b=sixdof(y,current_y);ch=combine(a,b)
    combined=merger(x,None,(current_x,np.ones(len(x),bool)),y,(current_y,np.ones(len(y),bool)),a)
    v={}
    for k,r in [('chain',ch),('merged',combined)]:
        assert r['ok'];err=[float(np.rad2deg((Re.inv()*Rotation.from_rotvec(r['orientation'])).magnitude())),float(1000*np.linalg.norm(ce-r['translation']))]
        assert max(err)<1e-3
        v[k]=err
    write(HERE/'geometry-test.json',dict(points_first=len(x),distinct_new_points_mid=len(y),errors_deg_mm=v))
if __name__=='__main__':main()
