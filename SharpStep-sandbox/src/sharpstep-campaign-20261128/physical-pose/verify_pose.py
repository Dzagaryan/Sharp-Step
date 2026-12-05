"""Reconstruct orientation reference and mean paired error independently from raw logs."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
import cv2,h5py
import numpy as np
from scipy.spatial.transform import Rotation
from data import HERE,CACHE,STARTS,calibration,load,save


def angle(a,b):
    relative=a.T@b
    skew=np.array([relative[2,1]-relative[1,2],relative[0,2]-relative[2,0],relative[1,0]-relative[0,1]])
    return math.degrees(math.atan2(np.linalg.norm(skew)/2,(np.trace(relative)-1)/2))


def main():
    output={};checks=0;maxerr=0.
    official=json.loads((HERE/"results.json").read_text())
    logs=list(csv.DictReader((HERE/"windows.csv").open()))
    lookup={(r["ride"],int(r["block"]),int(r["slot"]),r["method"]):r for r in logs}
    for ride in ("calibration","holdout"):
        data,blocks,_=load(ride);R=calibration(data,ride)["axes"][0];ts=data["imu_t"];w=data["gyro"]
        deltas=[]
        for b in range(6):
            records={k:json.loads((HERE/"records"/f"{ride}-{b}-{k}.json").read_text()) for k in ("raw","first_blind","photon","deepgyro")}
            for pos,slot in enumerate(STARTS):
                expected_ids=blocks[b].rgb_idx[0][slot+np.arange(12),1]
                first=records["raw"][pos]
                assert np.array_equal(first["left_ids"],expected_ids)
                born,finish=data["left_t"][expected_ids[[0,-1]]]
                t=np.r_[born,ts[(ts>born)&(ts<finish)],finish]
                interp=np.stack([np.interp(t,ts,col) for col in w.T],axis=1)
                # Integrate in the native VectorNav frame and change coordinates only at the end.
                inc=np.diff(t)[:,None]*(interp[:-1]+interp[1:])*.5
                rotation=Rotation.identity()
                for d in inc:
                    rotation=rotation*Rotation.from_rotvec(d)
                true=R@rotation.as_matrix()@R.T
                estimated={}
                for k,rr in records.items():
                    r=rr[pos];published=lookup[ride,b,slot,k]
                    assert r["left_ids"]==expected_ids.tolist()
                    sol=r["solution"];wo=Rotation.from_rotvec(sol["orientation"] or [0,0,0]).as_matrix()
                    value=angle(wo,true);e=abs(value-float(published["zero_fallback_error_deg"]))
                    maxerr=max(maxerr,e);checks+=1
                    assert e<1e-7
                    if sol["ok"]:estimated[k]=value
                if "raw" in estimated and "first_blind" in estimated:
                    deltas.append(estimated["raw"]-estimated["first_blind"])
        gold=official[ride]["comparisons"]["raw_minus_first_blind"]["paired"]["nominal"]
        assert abs(mean(deltas)-gold["mean"])<1e-8 and len(deltas)==gold["n"]
        output[ride]=dict(n_common=len(deltas),paired_difference_deg=mean(deltas))
    save("verification.json",dict(recomputed_window_arms=checks,max_angular_error_difference_deg=maxerr,
                                  common_pair=output,checked_all_recorded_ids=True))


if __name__=="__main__":
    main()
