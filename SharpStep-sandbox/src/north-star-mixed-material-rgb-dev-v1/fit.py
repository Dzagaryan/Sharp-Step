"""Калибровка только на прежних нейтральных доставленных RGB одного другого старта."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from mixed import Detector

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"north-star-wide-adc-servo-integration-dev-v1"/"cases"


def fit():
    cv2.setNumThreads(1)
    values=[]
    paths=sorted(OLD.glob("anticipate-02-*/vision/motor-rgb.npz"))
    assert len(paths)==4
    rows={}
    for path in paths:
        model=Detector(None)
        deltas=[]
        with np.load(path) as vis:
            for i,rgb in zip(vis["frame_id"],vis["rgb"],strict=True):
                step=model.read(int(i),rgb)
                assert step["pure"] is None
                if step["delta_h"] is not None:
                    deltas.append(step["delta_h"])
            count=len(vis["frame_id"])
        rows[path.parents[1].name]=dict(receipts=count,measured=len(deltas),
                 min_h=min(deltas),max_h=max(deltas),archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        values.extend(deltas)
    thresholds={"red":max(2.,-min(values))+.5,"green":max(2.,max(values))+.5}
    # Хроматический знак аналитической линейной смеси на однородной площадке.
    orange=np.asarray([230,140,30]);summary={}
    for sign,color in (("red",[225,35,35]),("green",[35,225,35])):
        hues=[]
        for j in (0,5,12,18,24):
            rgb=np.rint(((24-j)*orange+j*np.asarray(color))/24).astype("u1").reshape(1,1,3)
            hues.append(int(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)[0,0,0]))
        summary[sign]=hues
    return dict(train=rows,thresholds=thresholds,synthetic_flat_mix_subsamples=[0,5,12,18,24],synthetic_hue=summary)


if __name__=="__main__":
    print(json.dumps(fit(),indent=2,sort_keys=True))
