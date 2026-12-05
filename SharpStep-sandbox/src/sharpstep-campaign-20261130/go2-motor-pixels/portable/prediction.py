import numpy as np
from scipy.spatial.transform import Rotation
from landmarks import stereo,choose,cycle,rigid,backward
def gyro(data,start,end,limit,axes):
    # Hold the last available packet across the guard; discard all packets
    # newer than the deadline before constructing increments.
    clock=data["imu_t"]
    cap=np.searchsorted(clock,limit,"right")
    assert cap>0
    known=clock[:cap]
    a=np.searchsorted(known,start,"right")-1
    assert a>=0
    sample=np.flatnonzero((known>start)&(known<end))
    times=np.r_[start,known[sample],end]
    indices=np.r_[a,sample]
    assert known[indices].max()<=limit
    increments=Rotation.from_rotvec((data["gyro"][indices]@axes.T)*np.diff(times)[:,None]).as_matrix()
    orientation=np.eye(3)
    for v in increments:orientation=orientation@v
    return Rotation.from_matrix(orientation)

def prep(past_images,rig):
    # Only past/current camera data enter this function. No future pixel or
    # candidate visibility information is used to select a forecast point.
    s0=stereo(past_images[1],rig)
    now=stereo(past_images[2],rig)
    probes,donors=choose(now)
    xyz=np.array([now["xyz"][i] for i in probes],"f8").reshape(-1,3)
    uv=now["x"][probes].astype("f8")
    # Other-cell current points establish previous relative pose.
    motion=rigid(now,s0,cycle(now,s0),donors,rig["K"][0])
    old,good=backward(past_images[2][0],past_images[1][0],uv)
    older,good2=backward(past_images[1][0],past_images[0][0],old)
    return dict(now=now,probes=probes,donors=donors,xyz=xyz,uv=uv,motion=motion,
                old=old,older=older,good=good,good2=good&good2)
