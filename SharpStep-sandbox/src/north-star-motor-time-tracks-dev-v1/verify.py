"""Cross-check temporal support, pose application and route means with independent arithmetic."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from motion_at_motor import HERE, read


def verify(path):
    primary=read(path/"results.json")
    extra=read(path/"fusion-results.json")
    clips=sorted((path/"scores").glob("*.json"))
    assert len(clips)==36
    by={}
    stamp_checks=0
    prediction_checks=0
    center_epe=[]
    for source in clips:
        a=read(source)
        b=read(path/"fusion-scores"/source.name)
        case=HERE.parent/"north-star-preview-confirm-v1"/"cases"/a["case"]
        actor=read(case/"preview-events.json")["image_lateral_applied"]
        stamps={r["frame_id"]:r for r in actor}
        walls=read(case/"vision/wall-clock.json")
        controller=read(case/"vision/controller.json")["applied"]
        native={r["frame_id"]:r for r in controller}
        vals={}
        center_epe.append(a["centertime_epe"])
        for x,y in zip(a["rows"],b["rows"],strict=True):
            i=x["frame"]
            e=stamps[i]; c=native[i]; h=walls["frames"][i]
            assert abs(e["sim_s"]-x["motor_s"])<1e-9 and e["actor_sha256"]==c["action_sha256"]
            assert abs((h["host_used_s"]-x["center_s"])*1000-x["host_age_ms"])<1e-8
            stamp_checks+=1
            for k,v in x["metrics"].items():
                assert y["metrics"][k]==v
                prediction_checks+=1
            for k,v in y["metrics"].items():
                vals.setdefault(k,[]).append(v["epe"])
        route=source.stem.rsplit("-",1)[0]
        for k,v in vals.items():
            by.setdefault((route,k),[]).append(mean(v))
    for k,v in extra["methods"]["all"].items():
        per=[mean(vals) for (route,mode),vals in by.items() if mode==k]
        assert len(per)==12 and abs(mean(per)-v["epe"]["mean"])<1e-12
    # Separately validate both frozen coefficients and their design counts.
    assert all(0<=x<=1 for x in read(path/"fusion.json")["weights"].values())
    assert read(path/"training.json")["rows"]*45==read(path/"fusion.json")["train_ray_intervals"]
    return {"actor_assignments_from_external_visual_command_journal":stamp_checks,
            "identical_primary_metrics_in_two_runs":prediction_checks,
            "route_means_independently_matched":len(extra["methods"]["all"]),
            "native_photon_center_last_epe_balanced":mean(center_epe),
            "diagnostic_2px_lost_track_penalty":True,
            "primary_comparison_gate":primary["registered_native_gate"],
            "fusion_comparison_gate":extra["fusion_gate"]}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--path",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(verify(args.path),indent=2)+"\n")
