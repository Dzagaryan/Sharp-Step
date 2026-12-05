from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
STEPS=np.array([4,11,20,32])
HORIZONS=STEPS*.005
PAST=np.arange(-40,1,2)
OFFSET=np.array([.15,0.,.15])

def samples(path,cuts):
    with np.load(path) as z:
        t=z["time_s"]
        i=np.rint(np.asarray(cuts)/.005).astype(int)
        assert np.allclose(t[i],cuts,atol=1e-8) and i.min()>=44 and (i+32).max()<len(t)
        def series(k):
            return z[k].reshape((len(t),-1))
        # IMU at 200 Hz, feet at 100 Hz plus 5 ms delivery, joints/target at 50 Hz plus 20 ms.
        h=i[:,None]+PAST
        gyro=series("imu")
        force=series("contacts_n").clip(0,200)
        jc=(h-4)//4*4;fc=(h-1)//2*2
        stamps=z["body_command_policy_use_s"]
        received=z["body_command_available_s"]
        cmd=z["body_command_m_s_rad_s"].reshape(-1,3)
        ci=np.searchsorted(received,t[h]+1e-10,"right")-1
        assert ci.min()>=0 and np.all(stamps[ci]<=t[h]+1e-8)
        x=np.concatenate((gyro[h],series("joints")[jc],force[fc],series("joint_target_rad")[jc],cmd[ci]),axis=2)
        q=series("camera_orientation_wxyz")
        rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
        pp=series("camera_position_m")
        pos=np.einsum("nij,nkj->nki",rot[i].transpose(0,2,1),pp[i[:,None]+STEPS]-pp[i,None])
        rr=rot[i,None].transpose(0,1,3,2)@rot[i[:,None]+STEPS]
        rv=Rotation.from_matrix(rr.reshape(-1,3,3)).as_rotvec().reshape(len(i),4,3)
        truth=np.concatenate((pos,rv),2)
        omega=gyro[i,:3]
        rv0=omega[:,None]*HORIZONS[None,:,None]
        mat=Rotation.from_rotvec(rv0.reshape(-1,3)).as_matrix().reshape(len(i),4,3,3)
        v=np.c_[cmd[ci[:,-1],:2],np.zeros(len(i))]
        position=v[:,None]*HORIZONS[None,:,None]+mat@OFFSET-OFFSET
        prior=np.concatenate((position,rv0),2)
    return x.astype("f4"),truth.astype("f4"),prior.astype("f4")
