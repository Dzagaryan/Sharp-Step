"""Run the frozen first PnP and a guarded second pass only after an observed refusal."""
import json,os,platform,sys,time
from pathlib import Path
import cv2,h5py
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from register import HERE
from data import CACHE,load,calibration
import geometry
from geometry import integral,solve_window,triangulate
from aggregate import err


def direct(a,b,rig):
    k,d=geometry.ORB.detectAndCompute(a,None);p,e=geometry.ORB.detectAndCompute(b,None)
    empty=(np.empty((0,3)),np.empty((0,2),"f4"))
    if d is None or e is None:return empty
    matches=[m for m in geometry.MATCH.match(d,e) if m.distance<=60]
    if not matches:return empty
    u=np.array([k[m.queryIdx].pt for m in matches],"f4")
    v=np.array([p[m.trainIdx].pt for m in matches],"f4")
    disp=rig["sign"]*(u[:,0]-v[:,0])
    use=(abs(u[:,1]-v[:,1])<=2)&(disp>=1.5)&(disp<=160)
    return triangulate(u[use],v[use],rig["P"]) if use.any() else empty


def lidar_reference(rig):
    with h5py.File(CACHE/"short/data.h5") as h:
        t=h["ouster/odom/t"][:];R=h["ouster/odom/map_T_lidart"][:,:3,:3]
        mount=rig["axes"][0]@h["calib/imgl_T_imu"][:3,:3].T@h["ouster/imgl_T_ouster"][:3,:3]
    return t,Slerp(t,Rotation.from_matrix(R)),Rotation.from_matrix(mount).inv()


def references(data,rig,a,b,lidar):
    out={label:integral(data,a+dt,b+dt,rig["axes"][0]).as_rotvec().tolist() for label,dt in
         (("nominal",0.),("lag-10",-.010),("lag+10",.010),("wrong_time",1.))}
    out["inverse"]=(-np.asarray(out["nominal"])).tolist()
    if lidar is not None:
        t,slerp,l2c=lidar
        if t[0]<=a and b<=t[-1]:
            endpoints=slerp([a,b])*l2c
            out["lidar"]=(endpoints[0].inv()*endpoints[1]).as_rotvec().tolist()
    return out


def images(ride,w,rig):
    ims=[]
    for s,side in enumerate(("left","right")):
        path=HERE/"frames"/f"{ride}-{w['id']:03d}-{side}.npz"
        deadline=time.monotonic()+7200
        while not path.is_file() and time.monotonic()<deadline:time.sleep(1)
        with np.load(path) as z:
            assert z["frame_id"].tolist()==(w["left_ids"] if s==0 else [w["right_id"]])
            ims.append([cv2.remap(img,*rig["maps"][s],cv2.INTER_LINEAR) for img in z["gray"]])
    return ims[0],ims[1][0]


def timed(left,right,rig):
    wall,cpu=time.perf_counter_ns(),time.process_time_ns()
    x=solve_window(left,right,rig)
    return x,dict(wall_ms=(time.perf_counter_ns()-wall)/1e6,cpu_ms=(time.process_time_ns()-cpu)/1e6)


def run(ride,lane,total):
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    data,_,_=load(ride);rig=calibration(data,ride)
    lid=lidar_reference(rig) if ride=="calibration" else None
    d=json.loads((HERE/"design.json").read_text())[ride]["windows"]
    for idx,w in enumerate(d[lane::total]):
        path=HERE/"records"/f"{ride}-{w['id']:03d}.json"
        if path.is_file():continue
        left,right=images(ride,w,rig)
        if idx==0:
            # Warm up CPU/load OpenCV without knowing the window outcome or choosing a parameter.
            geometry.ORB.detectAndCompute(left[0],None)
        first,t1=timed(left,right,rig);backup=None;t2=dict(wall_ms=0.,cpu_ms=0.)
        if not first["ok"]:
            old=geometry.landmarks;geometry.landmarks=direct
            try:
                backup,t2=timed(left,right,rig)
            finally:
                geometry.landmarks=old
        r=references(data,rig,w["left_s"][0],w["left_s"][-1],lid)
        out=dict(ride=ride,id=w["id"],bin=w["bin"],start_s=w["left_s"][0],end_s=w["left_s"][-1],
                 first=first,backup=backup,first_time=t1,backup_time=t2,ref=r,affinity=sorted(os.sched_getaffinity(0)),
                 cv2=cv2.__version__,platform=platform.machine())
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out,allow_nan=False)+"\n");tmp.replace(path)
    print(ride,lane,"finished",flush=True)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
