"""Serial replay of each registered global shutter against its own 96-sample reference."""
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from render import Renderer,to_uint8
from gather_launcher import load


def verify(case,origin,rotation,seed,stages):
    with np.load(case/"physics/trajectory.npz") as z:
        t=z["time_s"];xyz=z["camera_position_m"][0]
        pose=Slerp(t,Rotation.from_quat(z["camera_orientation_wxyz"][0][:,[1,2,3,0]]))
    view=Renderer.from_pose(origin,rotation,seed,True)
    view.call=load()
    samples=[]
    for i,stage in sorted(stages.items()):
        ims=[]
        for n in (24,96):
            times=(i+.5)/30+((np.arange(n)+.5)/n-.5)*(stage["exposure_ms"]/1000)
            pos=np.column_stack([np.interp(times,t,col) for col in xyz.T])
            summed=np.zeros_like(view.linear,dtype=np.float64)
            for p,r in zip(pos,pose(times).as_matrix()):
                view.paint(p,r)
                summed+=view.linear
            ims.append(to_uint8(summed/n))
        assert hashlib.sha256(ims[0]).hexdigest()==stage["integrated_rgb_sha256"],("N24 checksum",i)
        diff=np.abs(ims[0].astype("i2")-ims[1].astype("i2"))
        samples.append((float(diff.mean()),float(np.quantile(diff,.99))))
    return dict(n=len(samples),matched_sha=len(samples),max_mae=max(v[0] for v in samples),
                max_pixel_p99=max(v[1] for v in samples),
                passed=all(a<=.25 and b<=2 for a,b in samples))
