"""Locate actual initialization losses on raw anchors without altering any pose estimate."""
import json
import cv2
import numpy as np
from data import HERE,STARTS,load,calibration
from geometry import LK,MATCH,triangulate
from aggregate import write_csv


def main():
    cv2.setNumThreads(1);rows=[]
    for ride in ("calibration","holdout"):
        data,_,_=load(ride);rig=calibration(data,ride)
        for b in range(6):
            raw=json.loads((HERE/"fast-records"/f"{ride}-{b}.json").read_text())
            with np.load(HERE/"frames"/f"{ride}-left-{b}.npz") as z:l=z["gray"][::12]
            with np.load(HERE/"frames"/f"{ride}-right-{b}.npz") as z:r=z["gray"]
            for j,slot in enumerate(STARTS):
                a,c=[cv2.remap(x,*maps,cv2.INTER_LINEAR) for x,maps in zip((l[j],r[j]),rig["maps"])]
                for thr in (7,20):
                    orb=cv2.ORB_create(nfeatures=1400,fastThreshold=thr)
                    k,d=orb.detectAndCompute(a,None);p,e=orb.detectAndCompute(c,None)
                    mm=MATCH.match(d,e) if d is not None and e is not None else []
                    h=[m for m in mm if m.distance<=60]
                    u=np.array([k[m.queryIdx].pt for m in h],"f4").reshape(-1,2)
                    v=np.array([p[m.trainIdx].pt for m in h],"f4").reshape(-1,2)
                    epi=abs(u[:,1]-v[:,1])<=2
                    disp=(u[:,0]-v[:,0])*rig["sign"]
                    valid=epi&(disp>=1.5)&(disp<=160)
                    x,y=u[valid],v[valid];num_lk=0;num_3d=0
                    if len(x):
                        new,ok,_=cv2.calcOpticalFlowPyrLK(a,c,x[:,None],y[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**LK)
                        new=new[:,0];disp=(x[:,0]-new[:,0])*rig["sign"]
                        good=(ok[:,0]>0)&(np.linalg.norm(new-y,axis=1)<=3)&(abs(x[:,1]-new[:,1])<=1.5)&(disp>=1.5)&(disp<=160)
                        num_lk=sum(good)
                        if num_lk:num_3d=len(triangulate(x[good],new[good],rig["P"])[0])
                    m=raw[j]["arms"]["cap"+str(thr)]
                    assert num_3d==m["initial"]
                    rows.append(dict(ride=ride,block=b,slot=int(slot),threshold=thr,geometric_ok=m["ok"],
                                     corners_l=len(k),corners_r=len(p),mutual=len(mm),hamming=len(h),epipolar=int(epi.sum()),
                                     disparity=len(x),refined=int(num_lk),triangulated=num_3d,final_tracks=m["tracks"]))
    write_csv("anchor-stages.csv",rows)


if __name__=="__main__":
    main()
