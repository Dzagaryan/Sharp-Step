"""Estimate missing angular poses with original binocular ORB coordinates."""
import json
import cv2
import numpy as np
from data import HERE,STARTS,load,calibration,save
import geometry
from aggregate import err,stats


def direct(left,right,rig):
    a,da=geometry.ORB.detectAndCompute(left,None);b,db=geometry.ORB.detectAndCompute(right,None)
    m=[z for z in geometry.MATCH.match(da,db) if z.distance<=60]
    u=np.asarray([a[z.queryIdx].pt for z in m],"f4");v=np.asarray([b[z.trainIdx].pt for z in m],"f4")
    disp=rig["sign"]*(u[:,0]-v[:,0])
    use=(abs(u[:,1]-v[:,1])<=2)&(disp>=1.5)&(disp<=160)
    return geometry.triangulate(u[use],v[use],rig["P"])


def main():
    cv2.setNumThreads(1)
    data,_,_=load("calibration");rig=calibration(data,"calibration")
    out=[];orig=[];recovered=[]
    for b in range(6):
        rows=json.loads((HERE/"records"/f"calibration-{b}-raw.json").read_text())
        for j,r in enumerate(rows):
            ref=r["references"]["nominal"];sol=r["solution"]
            old=err(sol["orientation"] or [0.,0.,0.],ref);orig.append(old)
            if sol["ok"]:
                recovered.append(old);continue
            with np.load(HERE/"frames"/f"calibration-left-{b}.npz") as z:
                imgs=[cv2.remap(img,*rig["maps"][0],cv2.INTER_LINEAR) for img in z["gray"][12*j:12*(j+1)]]
            with np.load(HERE/"frames"/f"calibration-right-{b}.npz") as z:
                right=cv2.remap(z["gray"][j],*rig["maps"][1],cv2.INTER_LINEAR)
            old_method=geometry.landmarks;geometry.landmarks=direct
            try:
                fallback=geometry.solve_window(imgs,right,rig)
            finally:
                geometry.landmarks=old_method
            value=err(fallback["orientation"] or [0.,0.,0.],ref);recovered.append(value)
            out.append(dict(block=b,slot=r["slot"],primary=sol,fallback=fallback,zero_error_deg=old,fallback_error_deg=value))
    assert len(out)==3
    save("failure-results.json",dict(failed_windows=out,n=36,previous=stats(orig),with_fallback=stats(recovered),
                                    valid_after_fallback=33+sum(r["fallback"]["ok"] for r in out)))


if __name__=="__main__":
    main()
