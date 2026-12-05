"""Check point evaluation counts, guards and exact non-overlap of all assigned clocks."""
import json
from pathlib import Path
import numpy as np

from prediction import gyro
from source import C,H,load,calibration,write


def main():
    design=json.loads((H/"design.json").read_text())
    reported=json.loads((H/"results.json").read_text())
    status={}
    for tag,cohort in design.items():
        data,_,_=load(tag);k=calibration(data,tag)
        used={side:[] for side in ("left","right")}
        ages=[]
        for w in cohort["windows"]:
            t=w["t"][2]; T=t+.03; c=T-.0025
            for side in used:used[side].extend(w[side])
            mask=data["imu_t"]<=c
            e=gyro(data,t,T,c,k["axes"][0])
            data_cut=dict(imu_t=data["imu_t"][mask],gyro=data["gyro"][mask])
            no_future=gyro(data_cut,t,T,c,k["axes"][0])
            assert (e.inv()*no_future).magnitude()<1e-13
            ages.append(1000*(T-data_cut["imu_t"][-1]))
        assert all(len(ids)==len(set(ids)) for ids in used.values())
        prior=json.loads((C/"physical-pose-rescue/design.json").read_text())[tag]["windows"]
        assert not set(used["left"]).intersection(j for row in prior for j in row["left_ids"])
        assert not set(used["right"]).intersection(row["right_id"] for row in prior)
        outputs=list((H/"measurements"/tag).glob("*.json"))
        assert len(outputs)==len(cohort["windows"])
        rows=[json.loads(p.read_text()) for p in outputs]
        assert sum(r["visible"] for r in rows if r["visible"]>=5)==reported[tag]["scored_points"]
        status[tag]=dict(windows=len(rows),max_future_truncation_error_under_rad=1e-13,
                         actual_last_packet_age_ms=np.quantile(ages,[0,.5,1]).tolist())
    write(H/"verified.json",status)


if __name__=="__main__":main()

