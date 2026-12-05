from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import cv2
import numpy as np
import joblib
from scipy.spatial.transform import Rotation
from gate import features,mix
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"physical-temporal-pose"))
from anymal_pose import observed,vis,follow,read,CACHE,frame,attitude

def one(tag):
    cv2.setNumThreads(1)
    ca,cam=read(CACHE/tag,"hdr_front",["timestamp","sequence_id"])
    sa,imu=read(CACHE/tag,"stim320_imu",["timestamp","ang_vel"])
    _,body=read(CACHE/tag,"anymal_imu",["timestamp","ang_vel"])
    base=cam["timestamp"][0];ts=cam["timestamp"]-base
    tb=body["timestamp"]-base;ti=imu["timestamp"]-base
    axes=np.array(json.loads((HERE.parent/"anymal-target-at-time/calibration.json").read_text())["body_to_camera"])
    driver=body["ang_vel"]@axes.T
    stim=(frame(ca)*frame(sa).inv()).apply(imu["ang_vel"])
    k=np.array(ca["camera_info"]["K"],dtype=float).reshape(3,3);k[:2]/=4;k[:2,2]-=[48.375,52.375]
    models={l:joblib.load(HERE/f"gate-{l}.pkl") for l in (50,200,1000)}
    for start in (130,240,460,570):
        key=tag+"_"+str(start);result={}
        target=HERE/"geometry"/(key+".json")
        if target.is_file():
            continue
        times=ts[[start,start+11]]
        def delta(clock,w):
            r=attitude(clock,w,times)
            return r[0].inv()*r[1]
        ref=delta(ti,stim);fallback=delta(tb,driver)
        with np.load(HERE/"parents/robot"/(key+".npz")) as z,np.load(HERE/"robot-inputs"/(key+".npz")) as inp:
            for l,ms in ((50,20),(200,12),(1000,8)):
                raw=inp[f"raw_{l}_{ms}"]
                sets={m:z[f"{m}_{l}"] for m in ("classic","mixed","old","bm","bm4")}
                a,b=sets["classic"],sets["mixed"]
                w=models[l]["model"].predict(np.vstack([features(u,c,q) for u,c,q in zip(raw,a,b)])).clip(0,1).reshape(12,-1)
                sets.update(raw=raw,camera=inp["sharp"],adaptive=[mix(c,q,g) for c,q,g in zip(a,b,w)],
                    constant=[mix(c,q,models[l]["constant"]) for c,q in zip(a,b)])
                common=observed(cv2.cvtColor(raw[0],cv2.COLOR_RGB2GRAY))
                group={}
                for name,colors in sets.items():
                    gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in colors];solves={}
                    for label,pts in (("own",observed(gray[0])),("common",common)):
                        ids,to=follow(gray,pts)
                        keep=(to[:,1]>=54)&(to[:,1]<162)
                        calc=vis.orientation(pts[ids][keep],to[keep],k,None)
                        ok=calc["pose"] is not None
                        q=Rotation.from_rotvec(calc["pose"]) if ok else Rotation.identity()
                        err=lambda v:float(np.rad2deg((ref.inv()*v).magnitude()))
                        solves[label]=dict(ok=ok,features=len(pts),tracks=int(keep.sum()),support=calc["support"],
                            zero_error=err(q),gyro_error=err(q if ok else fallback))
                    group[name]=solves
                result[l]=group
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(dict(id=key,tag=tag,rows=result),allow_nan=False)+"\n")
        print(key,flush=True)
if __name__=="__main__":
    tags=sorted(p.parent.name for p in CACHE.glob("*/hdr_frames.tar"))
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(one,tags))
