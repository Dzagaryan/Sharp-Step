"""Known 3-D stereo scene with nonzero translation and calibrated angular motion."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from data import calibration,load,save
from geometry import triangulate,pnp,integral


def main():
    data,_,_=load("calibration");rig=calibration(data,"calibration")
    rng=np.random.default_rng(281);n=100
    xyz=rng.uniform([-2,-1.25,4],[2,1.25,10],size=(n,3))
    def project(p,m):
        v=np.column_stack([m,np.ones(len(m))])@p.T
        return v[:,:2]/v[:,2:]
    left,right=[project(p,xyz) for p in rig["P"]]
    pts,uv=triangulate(left,right,rig["P"]);assert len(pts)==n
    expected=Rotation.from_euler("xyz",[2.,-5.,1.5],degrees=True)
    locations=expected.inv().apply(xyz-np.array([.12,-.04,.07]))
    px=project(rig["P"][0],locations)
    px[:8]+=rng.uniform(20,60,(8,2))
    solution=pnp(pts,px,rig["K"][0],rig["size"]);assert solution["ok"]
    observed=Rotation.from_rotvec(solution["orientation"])
    err=np.rad2deg((observed.inv()*expected).magnitude())
    reverse=np.rad2deg((observed*expected).magnitude())
    t=np.arange(0,1,.0025);a,b=.105,.475;w=expected.as_rotvec()/(b-a)
    gyro=np.broadcast_to(w@rig["axes"][0],(len(t),3))
    ref=integral(dict(imu_t=t,gyro=gyro),a,b,rig["axes"][0])
    referr=np.rad2deg((ref.inv()*expected).magnitude())
    assert err<1e-5 and reverse>10 and referr<1e-8
    save("synthetic.json",dict(n=n,planted_wrong_matches=8,pnp=solution,
                               triangulation_max_m=float(abs(xyz-pts).max()),correct_error_deg=err,
                               inverted_error_deg=reverse,gyro_error_deg=referr))


if __name__=="__main__":
    main()
