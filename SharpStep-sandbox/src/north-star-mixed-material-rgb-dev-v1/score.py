"""Оценивает фиксированную модель на старых нейтральных и новых цветных записях."""
import json
from pathlib import Path

import cv2
import numpy as np

from mixed import Detector
from fit import HERE,OLD

LIVE=HERE.parent/"north-star-wide-adc-phase-live-dev-v1"
CHECK=HERE.parent/"north-star-wide-material-freshness-dev-v1"


def read(path):
    return json.loads(path.read_text())


def decisions(ids,stack,thresholds):
    detector=Detector(thresholds)
    return {int(i):detector.read(int(i),frame) for i,frame in zip(ids,stack,strict=True)}


def evaluate():
    cv2.setNumThreads(1)
    thresholds=read(HERE/"calibration.json")["thresholds"]
    old={}
    for path in sorted(OLD.glob("*/vision/motor-rgb.npz")):
        with np.load(path) as data:
            decoded=decisions(data["frame_id"],data["rgb"],thresholds)
        name=path.parents[1].name
        old[name]=dict(frames=len(decoded),nonempty=sum(v["delta_h"] is not None for v in decoded.values()),
                       false_signs=[dict(i=i,**v) for i,v in decoded.items() if v["sign"] is not None],
                       split="calibration" if name.startswith("anticipate-02-") else "heldout_neutral")
    design=read(LIVE/"design.json")
    primary=read(CHECK/"results.json")
    assert primary["assigned"]==24 and len(primary["runs"])==24
    rows=[]
    for original in primary["runs"]:
        rid,color,arm=(original[k] for k in ("route","color","arm"))
        path=LIVE/"cases"/f"{rid}-{color}-{arm}"
        ev=read(path/"events.json")
        acts={a["selected"]:a for a in ev["acts"] if a["selected"] is not None}
        with np.load(path/"vision/motor-rgb.npz") as m, np.load(path/"vision/frames.npz") as v:
            ids,received=m["frame_id"],m["rgb"]
            enhanced=v["enhanced"]
            np.testing.assert_array_equal(ids,list(acts))
            np.testing.assert_array_equal(received,enhanced[ids])
            observed=decisions(ids,received,thresholds)
            # Вторая причинная копия получает все произведённые кадры, включая вытесненные.
            # Она служит только независимой отрицательной проверке нулевых экспозиций.
            all_rgb=decisions(range(len(enhanced)),enhanced,thresholds)
            sub=v["subframe_s"];ms=v["ms"]
        cue=read(path/"material-witness.json")["native_s"]
        new=np.sum(sub>=cue-1e-12,axis=1)
        source=next((i for i,v in observed.items() if v["sign"] is not None),None)
        pure_source=next((i for i,v in observed.items() if v["pure"] is not None),None)
        assert pure_source==original["source"]["frame"] and acts[pure_source]["tick"]==original["source"]["tick"]
        first=None
        if source is not None:
            a=acts[source]
            first=dict(i=source,tick=a["tick"], sign=observed[source]["sign"], original_tick=original["source"]["tick"],
                       gain_ms=(original["source"]["tick"]-a["tick"])*20,
                       n_new=int(new[source]), ms=int(ms[source]), delta_h=observed[source]["delta_h"],
                       source_rgb=observed[source]["pure"] or "mixed", native_ms=(a["sim"]-cue)*1000,
                       existing_native_cutoff_tick=original["source"]["tick"])
        def negatives(values):
            chosen=[(i,v) for i,v in values.items() if new[i]==0]
            return dict(frames=len(chosen),false_signs=[dict(i=i,**v) for i,v in chosen if v["sign"]])
        spec=next(row for row in design["clips"] if row["clip_id"]==rid)
        central=spec["cue_frame"]
        near=[]
        for i in range(central-1,central+3):
            z=observed.get(i)
            near.append(dict(i=i,n_new=int(new[i]),ms=int(ms[i]),tick=acts[i]["tick"] if z else None,
                             pure=z["pure"] if z else None,alternative=z["sign"] if z else None,
                             delta_h=z["delta_h"] if z else None))
        status=("no_event" if first is None else "before_event" if first["n_new"]==0 else
                "wrong_color" if first["sign"]!=color else "correct")
        rows.append(dict(route=rid,color=color,arm=arm,first=first,classification=status,
                         pre_selected=negatives(observed),pre_all=negatives(all_rgb),
                         nearby=near,selected=len(observed),produced=len(all_rgb)))
    nheld=sum(len(v["false_signs"]) for v in old.values() if v["split"]=="heldout_neutral")
    route_pass=(not nheld and all(r["classification"]=="correct" and not r["pre_selected"]["false_signs"] and
                                    not r["pre_all"]["false_signs"] for r in rows)
                and any(r["first"]["gain_ms"]>=20 for r in rows if r["first"] is not None))
    return dict(old=old,rows=rows,eligible_for_native=bool(route_pass))


if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2,sort_keys=True,allow_nan=False))
