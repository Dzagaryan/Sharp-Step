"""Predict a physical landmark from image history and explicitly limited gyro packets."""
import numpy as np
from scipy.spatial.transform import Rotation

from landmarks import backward,cycle,project,rigid,stereo,choose

VIS=("hold","indiv","accel","rigid","mix")
CONTROL=("rot","residual")
METHOD=("metric","metric_residual")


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


def predict(p,rig,data,target_time,old_time,now_time,older_time,mode):
    # target_time is the requested sampling instant, not the future image.
    uv,X=p["uv"],p["xyz"]
    k=rig["K"][0]; axes=rig["axes"][0]
    dt=target_time-now_time
    ratio=dt/(now_time-old_time)
    motion=p["motion"]
    prev_rot,t=motion if motion is not None else (Rotation.identity(),np.zeros(3))
    baseline=project(k,X)
    def map_(r,shift):
        return uv + project(k,r.inv().apply(X-shift))-baseline if len(X) else uv.copy()
    rigid_forecast=map_(Rotation.from_rotvec(prev_rot.as_rotvec()*ratio),t*ratio)
    indiv=np.where(p["good"][:,None],uv+(uv-p["old"])*ratio,uv)
    # Acceleration finite difference is damped by 1/2 relative to a full
    # constant-acceleration extrapolator at equal intervals.
    old_v=(p["old"]-p["older"])/(old_time-older_time)
    now_v=(uv-p["old"])/(now_time-old_time)
    accel=np.where(p["good2"][:,None],indiv+.5*dt*(now_v-old_v),indiv)
    local=np.where(p["good"][:,None],indiv,rigid_forecast)
    result=dict(hold=uv,indiv=indiv,accel=accel,rigid=rigid_forecast,mix=.5*(local+rigid_forecast))
    limit=(now_time if mode=="forecast" else target_time)-.0025
    future=gyro(data,now_time,target_time,limit,axes)
    previous=gyro(data,old_time,now_time,min(limit,now_time),axes)
    pure=map_(future,np.zeros(3))
    previous_rot_displacement=baseline-project(k,previous.apply(X)) if len(X) else uv
    residual=np.where(p["good"][:,None],(uv-p["old"]-previous_rot_displacement)*ratio,0)
    metric=map_(future,t*ratio)
    result.update(rot=pure,residual=pure+residual,metric=metric,metric_residual=metric+.5*(local-rigid_forecast))
    return result


def reference(p,future_images,rig):
    future=stereo(future_images,rig)
    links=cycle(p["now"],future)
    pose=rigid(p["now"],future,links,p["donors"],rig["K"][0])
    allids=[i for i,probe in enumerate(p["probes"]) if probe in links]
    if pose is None or not allids:
        return np.array([],int),np.empty((0,2)),np.empty((0,2)),len(allids),pose is not None
    ii=np.array(allids,int)
    observed=np.array([future["x"][links[p["probes"][j]]] for j in ii])
    expected=project(rig["K"][0],pose[0].apply(p["xyz"][ii])+pose[1])
    consistent=np.linalg.norm(observed-expected,axis=1)<=2.
    return ii[consistent],observed[consistent],expected[consistent],len(ii),True

