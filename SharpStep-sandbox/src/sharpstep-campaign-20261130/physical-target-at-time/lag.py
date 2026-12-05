"""Frozen-predictor sensitivity to recorded IMU freshness and independent motor-clock geometry."""
import json,sys
from pathlib import Path
import cv2
import numpy as np

from analyze import paired
from measure import ShortReferences
from prediction import prep,predict,reference
from source import H,load,calibration,write

LAGS=(2.5,5,10,20,32.5)


def run(ride,lane,lanes):
    cv2.setNumThreads(1)
    data,_,_=load(ride);rig=calibration(data,ride)
    short=ShortReferences(rig) if ride=="calibration" else None
    sel=json.loads((H/"selection.json").read_text())["settings"]["at_target"]
    source=json.loads((H/"design.json").read_text())[ride]["windows"]
    dest=H/"sensitivity"/ride;dest.mkdir(parents=True,exist_ok=True)
    for w in source[lane::lanes]:
        j=w["j"]
        original=json.loads((H/"measurements"/ride/f"{j}.json").read_text())
        if original["visible"]<5:continue
        with np.load(H/"frames"/ride/f"{j}-left.npz") as l,np.load(H/"frames"/ride/f"{j}-right.npz") as r:
            stereo=list(zip(l["gray"],r["gray"]))
        p=prep(stereo[:3],rig)
        t2,t1,t,actual=w["t"];T=t+.03
        iid,target,geom,_,_=reference(p,stereo[3],rig)
        assert len(iid)==original["visible"]
        record=dict(j=j,block=w["block"],n=len(iid),delays={})
        def get_pred(cut,T):
            ix=np.searchsorted(data["imu_t"],cut,"right")
            src=dict(imu_t=data["imu_t"][:ix],gyro=data["gyro"][:ix])
            return predict(p,rig,src,T,t1,t,t2,"at_target")
        for lag in LAGS:
            estimate=get_pred(T-lag*.001,T)
            row={}
            for label in ("visual","equal_imu","primary"):
                m=sel[label]
                e=.4*np.linalg.norm(estimate[m][iid]-target,axis=1)
                row[label]=float(np.quantile(e,.95))
                if lag==2.5:
                    np.testing.assert_allclose(e,original["errors"]["at_target"][m]["direct"],atol=1e-10)
            record["delays"][str(lag)]=row
        if short:
            tick=short.tick(actual)
            if tick is not None and abs(tick-actual)<=.001:
                P=short.project(t,tick,p["xyz"][iid],rig["K"][0])
                if P is not None:
                    pred=get_pred(tick-.0025,tick)
                    zz={}
                    for label in ("visual","equal_imu","primary"):
                        e=.4*np.linalg.norm(pred[sel[label]][iid]-P,axis=1)
                        zz[label]=float(np.quantile(e,.95))
                    record["motor_lidar"]=zz
                    record["motor_lidar_vs_near_camera"]=(.4*np.linalg.norm(target-P,axis=1)).tolist()
        write(dest/f"{j}.json",record)


def summarize():
    out={}
    for ride in ("calibration","holdout"):
        rows=[json.loads(f.read_text()) for f in sorted((H/"sensitivity"/ride).glob("*.json"))]
        info={}
        for lag in LAGS:
            vals={k:[r["delays"][str(lag)][k] for r in rows] for k in ("visual","equal_imu","primary")}
            info[str(lag)]=dict(n=len(rows),p95={k:float(np.mean(v)) for k,v in vals.items()},
                                visual_minus_imu=paired(rows,vals["visual"],vals["equal_imu"]),
                                visual_minus_primary=paired(rows,vals["visual"],vals["primary"]))
        out[ride]=dict(lags=info)
        motor=[r for r in rows if "motor_lidar" in r]
        if motor:
            vals={k:[r["motor_lidar"][k] for r in motor] for k in ("visual","equal_imu","primary")}
            out[ride]["motor_lidar"]=dict(n=len(motor),p95={k:float(np.mean(v)) for k,v in vals.items()},
                    visual_minus_primary=paired(motor,vals["visual"],vals["primary"]),near_camera_agreement=np.quantile(
                         [x for r in motor for x in r["motor_lidar_vs_near_camera"]],[.5,.95]).tolist())
    write(H/"sensitivity.json",out)


if __name__=="__main__":
    summarize() if sys.argv[1]=="summary" else run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

