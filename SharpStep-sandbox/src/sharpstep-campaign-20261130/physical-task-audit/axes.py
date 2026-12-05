"""Independent raw-only checks on three TRAIN missions and one reserved validation mission."""
import json
import sys
import tarfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from sensors import CACHE,HERE,SPEC,Reference,frame,read
from visual import solve


def candidates(tag, reference):
    ca,_ = read(CACHE/tag,"hdr_front",[])
    ga,imu = read(CACHE/tag,"stim320_imu",["ang_vel","lin_acc"])
    a = reference.axes
    b = frame(ca) * frame(ga).inv()
    steady = (reference.t >= 0) & (reference.t<=70) & (np.linalg.norm(imu["ang_vel"],axis=1)<.1)
    gravity = {l:rot.apply(np.median(imu["lin_acc"][steady],axis=0)).tolist() for l,rot in (("A",a),("B",b))} if steady.any() else {}
    return b*a.inv(),gravity,int(steady.sum())


def main(tag):
    cv2.setNumThreads(1)
    ref=Reference(tag)
    transform,gravity,static=candidates(tag,ref)
    windows=[]
    with tarfile.open(CACHE/tag/"hdr_frames.tar") as archive:
        for i in range(100,700,20):
            ids=np.arange(i,i+4)
            obs=ref.window(ids)
            if not obs["eligible"]:
                continue
            images=[]
            for j in ids:
                image=cv2.imdecode(np.frombuffer(archive.extractfile(f"hdr_front/{j:06d}.jpeg").read(),"u1"),cv2.IMREAD_COLOR)
                images.append(cv2.cvtColor(cv2.resize(image,(480,320),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY))
            sol=solve(images,ref.k,ref.d)
            visual=Rotation.identity() if sol["pose"] is None else Rotation.from_rotvec(sol["pose"])
            errors={}
            for dt in (-.1,-.01,0,.01,.1):
                times=ref.ts[ids]+dt
                if not ref.covered(times[0],times[-1]):
                    continue
                old=ref.at(times[0]).inv()*ref.at(times[-1])
                for name,truth in (("A",old),("B",transform*old*transform.inv())):
                    direct=float(np.rad2deg((visual.inv()*truth).magnitude()))
                    inverse=float(np.rad2deg((visual*truth).magnitude()))
                    errors[f"{name}_{dt:+.2f}"]=[direct,inverse]
            windows.append(dict(i=i,angle=obs["angle_deg"],pose=sol["pose"],errors=errors))
    report={}
    for arm in ("A","B"):
        for dt in (-.1,-.01,0,.01,.1):
            k=f"{arm}_{dt:+.2f}"
            rows=[r for r in windows if k in r["errors"]]
            direction=[r["errors"][k] for r in rows if r["angle"]>=1 and r["pose"] is not None]
            report[k]=dict(mean=float(np.mean([r["errors"][k][0] for r in rows])),
                           positive=sum(d<inv for d,inv in direction),denom=len(direction))
    out=dict(tag=tag,gravity=gravity,low_rate_samples=static,zero_deg=float(np.mean([r["angle"] for r in windows])),
             summary=report,windows=windows)
    (HERE/("axis-"+tag+".json")).write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main(sys.argv[1])

