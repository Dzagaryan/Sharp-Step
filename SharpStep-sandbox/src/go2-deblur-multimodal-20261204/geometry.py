"""Image-space motion descriptors; all homographies act on original full-resolution pixels."""
import numpy as np
from scipy.spatial.transform import Rotation
from data import HERE,FAST,get_module
author=get_module("native_author_gyro_input",FAST.parent/"modern-baseline/inputs.py")
A=np.array([[191.5,-276,0],[107.5,0,-276],[1,0,0]],dtype="f8")
def pose_maps(pose):
    n=len(pose)
    interp=np.empty((n,9,6))
    interp[:,::2]=pose;interp[:,1::2]=(pose[:,:-1]+pose[:,1:])*.5
    rr=Rotation.from_rotvec(interp[:,:,3:].reshape(-1,3)).as_matrix().reshape(n,9,3,3).swapaxes(-1,-2)
    shift=np.broadcast_to(np.eye(3),rr.shape).copy()
    shift[:,:,:,0]-=interp[:,:,:3]/1.5
    return (A@rr@shift@np.linalg.inv(A)).astype("f4")
def gyro_maps(rates):
    maps=[]
    for flu in rates:
        rate=flu[:,[1,2,0]]*[-1.,-1.,1.]
        step=[]
        for i in range(10):
            phase=i%5
            if phase!=4:
                step.append(author.rotation((rate[i]+.25*phase*(rate[i+1]-rate[i]))*.0025))
        left=[];right=[];r=np.eye(3)
        for q in step[:4][::-1]:
            r=r@q;left.append(r.T)
        r=np.eye(3)
        for q in step[4:]:
            r=q@r;right.append(r.copy())
        maps.append(author.K@np.stack(left[::-1]+[np.eye(3)]+right)@np.linalg.inv(author.K))
    return np.array(maps,dtype="f4")
