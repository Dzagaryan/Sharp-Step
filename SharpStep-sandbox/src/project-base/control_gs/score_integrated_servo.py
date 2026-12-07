"""Summarize the registered live route treatments with complete denominators."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from score_visual_servo import assess
from render import write_json


def score_trial(trial, limits, phases):
    result = assess(trial)
    camera = json.loads((trial/"vision/active-camera.json").read_text())
    control = json.loads((trial/"vision/controller.json").read_text())
    exposures = {}
    count_on_time = count_labelled = 0
    by_phase = {}
    for row, setting in zip(control["rows"],camera["frames"]):
        index=row["frame_id"]
        center=(index+.5)/30
        assert abs(setting["center_s"]-center)<1e-8 and setting["lock_s"]<=center-.020+1e-8
        ms=setting["exposure_ms"]
        assert ms==row["exposure_ms"] and abs(center+ms/2000-row["ready_s"])<1e-8
        if setting["selection"]!="missed-programming-fallback":
            assert setting["commit_s"] <= center-ms/2000+1e-8
        if setting["pose_computed_s"] is not None:
            assert setting["pose_computed_s"] <= row["service_start_s"]+1e-8
        exposures[ms]=exposures.get(ms,0)+1
        name=next(n for n,p in phases.items() if p["range"][0] <= index <= p["range"][1])
        limit=limits[name]["verified_age_ms"]
        if name not in by_phase:
            by_phase[name]={"frames":0,"on_time":0}
        by_phase[name]["frames"]+=1
        if limit is not None:
            count_labelled+=1
            ok=int(row["used_s"] is not None and (row["used_s"]-center)*1000 <= limit+1e-6)
            count_on_time+=ok
            by_phase[name]["on_time"]+=ok
    result.update(capture=camera["capture"],restoration=camera["restoration"],exposures_ms=exposures,
                  on_time=count_on_time,assessed=count_labelled,by_phase=by_phase,
                  source_sha256=camera["source_sha256"], fallback_count=sum(r["selection"]=="missed-programming-fallback" for r in camera["frames"]))
    return result


def summarize(records, declared):
    result={}
    for light in declared["lights"]:
        aggregates={}
        for cap,post in declared["arms"]:
            k=f"{cap}-{post}"
            per=[r for r in records if r["light"]==light and r["arm"]==k]
            n=sum(v["n_intended"] for v in per)
            if not per:
                continue
            qualified=[r for r in per if r["live_camera"]["output"]["eligible_tracks"]>0]
            ages=[v["all_p95_age_ms"] for v in per]
            aggregates[k]={"routes":len(per),"all_intended_frames":n,"used_frames":sum(v["n_used"] for v in per),
                "routes_with_eligible_tracks":len(qualified),
                "mean_route_endpoint_px192":float(np.mean([v["live_camera"]["output"]["endpoint_px_at_192"] for v in qualified])) if qualified else None,
                "mean_route_retention":float(np.mean([v["live_camera"]["output"]["retained_fraction"] for v in qualified])) if qualified else None,
                "mean_route_psnr_db":float(np.mean([v["live_camera"]["output"]["mean_frame_psnr_db"] for v in per])),
                "route_p95_age_ms":ages,"on_time_by_action_fraction":sum(v["on_time"] for v in per)/n if all(v["assessed"]==v["n_intended"] for v in per) else None,
                "max_route_p95_age_ms":max(ages) if all(v is not None for v in ages) else None,
                "fraction_within_33ms":float(np.average([v["fraction_used_within_33ms"] for v in per],weights=[v["n_intended"] for v in per])),
                "late_programming_fallback_count":sum(v["fallback_count"] for v in per)}
        result[light]=aggregates
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    spec=json.loads((args.root/"design.json").read_text())
    clock_dir=args.root.parent/"north-star-action-clock-v1"
    phase=json.loads((clock_dir/"design.json").read_text())["classes"]
    limits=json.loads((clock_dir/"challenge-results.json").read_text())["classes"]
    records=[]
    for clip in spec["clips"]:
        for light in spec["lights"]:
            for pre,post in spec["arms"]:
                arm=f"{pre}-{post}"
                path=args.root/clip["clip_id"]/str(light)/arm
                if args.partial and not (path/"vision/active-camera.json").is_file():
                    continue
                cache=path/"metrics.json"
                if cache.is_file():
                    trial=json.loads(cache.read_text())
                else:
                    trial=score_trial(path,limits,phase)
                    write_json(cache,trial)
                records.append(dict(clip=clip["clip_id"],seed=clip["seed"],light=light,arm=arm,**trial))
    write_json(args.root/("partial.json" if args.partial else "summary.json"),
               {"scheduled_routes":len(spec["clips"]),"scored_treatments":len(records),
                "physical_clock":"50Hz PhysX applied action, 30Hz exposure schedule, measured CPU service",
                "averaging":"Equal weight per route for quality, group counts shown; route-level p95s preserved for inference.",
                "conditions":summarize(records,spec),"trials":records})
