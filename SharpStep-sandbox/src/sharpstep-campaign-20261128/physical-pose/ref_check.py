"""Published bias-corrected VectorNav and independent-image LiDAR odometry on short ride."""
import json
import sys
import h5py
import hdf5plugin
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from data import HERE,CACHE,calibration,load,save
from geometry import integral
from aggregate import ARMS,avg,err,stats,interval,write_csv


def main(arms):
    data,_,_=load("calibration");rig=calibration(data,"calibration")
    with h5py.File(CACHE/"short/data.h5") as h:
        corrected=dict(data,gyro=h["vectornav/ang_vel"][:])
        t=h["ouster/odom/t"][:]
        pose=h["ouster/odom/map_T_lidart"][:]
        left_from_imu=h["calib/imgl_T_imu"][:3,:3]
        left_from_lidar=h["ouster/imgl_T_ouster"][:3,:3]
    assert (np.diff(t)>0).all() and np.allclose(pose[:,3],[0,0,0,1])
    rect_from_left=rig["axes"][0]@left_from_imu.T
    rect_from_lidar=Rotation.from_matrix(rect_from_left@left_from_lidar)
    # Source is T_map_lidar, so world-from-camera is T_map_lidar times T_lidar_rect.
    rotations=Slerp(t,Rotation.from_matrix(pose[:,:3,:3]))
    out=[];summary={}
    for block in range(6):
        values={arm:json.loads((HERE/"records"/f"calibration-{block}-{arm}.json").read_text()) for arm in arms}
        for j,r in enumerate(values["raw"]):
            start,end=r["left_s"][0],r["left_s"][-1]
            timeline=np.array([start,end])
            index=np.searchsorted(t,timeline,"right")
            assert (index>0).all() and (index<len(t)).all()
            endpoints=rotations(timeline)*rect_from_lidar.inv()
            lidar=(endpoints[0].inv()*endpoints[1]).as_rotvec().tolist()
            comp=integral(corrected,start,end,rig["axes"][0]).as_rotvec().tolist()
            refs=dict(original=r["references"]["nominal"],compensated=comp,lidar=lidar)
            for arm in arms:
                p=values[arm][j]["solution"]
                a=p["orientation"] if p["ok"] else [0.,0.,0.]
                out.append(dict(block=block,slot=r["slot"],method=arm,valid=p["ok"],
                                max_lidar_bracket_ms=1000*float(np.max(t[index]-t[index-1])),
                                compensated_change_deg=err(refs["original"],comp),lidar_change_deg=err(refs["original"],lidar),
                                zero_lidar_deg=err([0.,0.,0.],lidar),**{k:err(a,v) for k,v in refs.items()}))
    for arm in arms:
        rr=[r for r in out if r["method"]==arm]
        summary[arm]={k:stats([r[k] for r in rr if r["valid"]]) for k in ("original","compensated","lidar")}
    stats_ref={k:stats([r[k] for r in out if r["method"]=="raw"]) for k in
               ("compensated_change_deg","lidar_change_deg","max_lidar_bracket_ms","zero_lidar_deg")}
    comparisons={}
    for mode in ("original","compensated","lidar"):
        obs={}
        for r in out:obs.setdefault((r["block"],r["slot"]),{})[r["method"]]=r
        matched=[(i,a["raw"][mode]-a["first_blind"][mode]) for (i,_),a in obs.items()
                 if a["raw"]["valid"] and a["first_blind"]["valid"]]
        perblock=[avg([d for i,d in matched if i==b]) for b in range(6)]
        comparisons[mode]=dict(delta=stats([d for i,d in matched]),block=interval([v for v in perblock if v is not None]))
    tag="" if tuple(arms)==ARMS else "visual-"
    save(tag+"reference-results.json",dict(arms=summary,ref=stats_ref,comparisons=comparisons,
                                            max_lidar_bracket_ms=max(r["max_lidar_bracket_ms"] for r in out)))
    write_csv(tag+"reference-windows.csv",out)


if __name__=="__main__":
    main(ARMS[:3] if "--visual" in sys.argv else ARMS)
