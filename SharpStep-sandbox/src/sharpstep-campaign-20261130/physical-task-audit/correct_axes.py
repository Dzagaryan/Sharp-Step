"""Re-evaluate already frozen visual observations under independently verified archive axes."""
import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

import forecast_link
import summary
from axes import candidates
from sensors import HERE, MISSIONS, SPEC, Reference, read, frame, CACHE


class CheckedReference(Reference):
    def __init__(self, tag):
        super().__init__(tag)
        self.reframe, _, _ = candidates(tag,self)
        self.axes = self.reframe * self.axes

    def at(self, times):
        return self.reframe * super().at(times) * self.reframe.inv()


def confirm_axis():
    train=[]
    for tag in SPEC["train"]:
        audit=json.loads((HERE/("axis-"+tag+".json")).read_text())
        a,b=(audit["summary"][c+"_+0.00"] for c in ("A","B"))
        if tag == "2024-11-15-12-06-03":
            assert b["mean"]<a["mean"] and b["mean"]<audit["zero_deg"] and b["positive"] >= .8*b["denom"]
        else:
            assert b["mean"]<a["mean"]
            train.append((b["mean"],audit["zero_deg"],b["positive"],b["denom"]))
    assert len(train)==3
    e,z,pos,den=np.array(train).sum(0)
    assert e<z and pos>=.8*den


def main():
    confirm_axis()
    dest=HERE/"corrected"
    dest.mkdir(exist_ok=True)
    for tag in MISSIONS:
        ref=CheckedReference(tag)
        obs=json.loads((HERE/(tag+".json")).read_text())
        for r in obs:
            prev=r["ref"]
            corrected=ref.window(np.arange(r["start"],r["start"]+4))
            assert prev["eligible"]==corrected["eligible"]
            r["ref"]=corrected
            if not corrected["eligible"]:
                continue
            assert abs(prev["angle_deg"]-corrected["angle_deg"])<1e-10
            rot=Rotation.from_rotvec(corrected["pose"])
            for arm in r["arms"].values():
                estimate=Rotation.identity() if arm["pose"] is None else Rotation.from_rotvec(arm["pose"])
                arm["error_deg"]=float(np.rad2deg((estimate.inv()*rot).magnitude()))
                arm["error_inverse_deg"]=float(np.rad2deg((estimate.inv()*rot.inv()).magnitude()))
        (dest/(tag+".json")).write_text(json.dumps(obs,indent=1,allow_nan=False)+"\n")
    summary.HERE=dest
    summary.main()
    forecast_link.HERE=dest
    forecast_link.Reference=CheckedReference
    forecast_link.main()


if __name__=="__main__":
    main()

