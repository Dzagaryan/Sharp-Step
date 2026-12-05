"""Rebuild all-window errors, common coverage and source-window separation independently."""
import csv,json
import math
from pathlib import Path
from statistics import mean
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from register import HERE
from data import load,SLOTS


def angle(a,b):
    delta=cv2.Rodrigues(np.asarray(a,"f8"))[0].T@cv2.Rodrigues(np.asarray(b,"f8"))[0]
    za=np.linalg.norm([delta[2,1]-delta[1,2],delta[0,2]-delta[2,0],delta[1,0]-delta[0,1]])/2
    return math.degrees(math.atan2(za,(np.trace(delta)-1)/2))


def main():
    design=json.loads((HERE/"design.json").read_text());results=json.loads((HERE/"results.json").read_text())
    report={};maximum=0.
    for ride,d in design.items():
        state,blocks,_=load(ride);old=set(np.concatenate([b.rgb_idx[0][SLOTS,1].ravel() for b in blocks]))
        ids=[i for w in d["windows"] for i in w["left_ids"]]
        assert len(ids)==len(set(ids)) and not old.intersection(ids)
        changes=[];valid=0;calls=0;extra=0;bad=0
        for w in d["windows"]:
            f=HERE/"records"/f"{ride}-{w['id']:03d}.json";rec=json.loads(f.read_text())
            assert np.array_equal(state["left_t"][w["left_ids"]],w["left_s"])
            assert state["right_t"][w["right_id"]]==w["right_s"]
            original=rec["first"];boost=rec["backup"]
            y=rec["ref"]["nominal"];zero=[0.,0.,0.]
            a=original["orientation"] or zero
            if original["ok"]:
                assert boost is None and rec["backup_time"]==dict(wall_ms=0.,cpu_ms=0.)
                b=a;valid+=1
            else:
                assert boost is not None
                calls+=1;b=boost["orientation"] or zero
                if boost["ok"]:
                    extra+=1;bad+=angle(b,y)>angle(zero,y)
            changes.append(angle(a,y)-angle(b,y))
        gold=results[ride];delta=mean(changes);difference=abs(delta-gold["all_windows"]["improvement"]["mean"])
        maximum=max(maximum,difference)
        assert difference<1e-8
        assert [valid,calls,extra,bad]==[gold["coverage"][k] for k in ("basic_ok","calls","new","worse_than_zero")]
        logs=[]
        for side in ("left","right"):
            anchors=json.loads((HERE/"logs"/f"{ride}-{side}-seek.json").read_text())
            assert len(anchors)==8 and sum(a["count"] for a in anchors)==len(d["windows"])
            logs.extend(anchors)
        report[ride]=dict(windows=len(changes),fully_disjoint_left_image_ids=len(ids),verified_seek_sentinels=len(logs),
                          first_pass_valid=valid,backup_requests=calls,new_valid=extra,new_worse_than_identity=bad,
                          all_window_improvement_deg=delta)
    (HERE/"verification.json").write_text(json.dumps(dict(routes=report,max_rederived_delta_difference_deg=maximum),indent=2)+"\n")


if __name__=="__main__":
    main()
