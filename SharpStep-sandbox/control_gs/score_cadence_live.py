"""Compare bounded sensor waiting to immediate output on the same PhysX route seeds."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from render import write_json
from score_visual_servo import assess


def table(root):
    d=json.loads((root/"design.json").read_text())
    clock_dir=root.parent/"north-star-action-clock-v1"
    phases=json.loads((clock_dir/"design.json").read_text())["classes"]
    limits=json.loads((clock_dir/"challenge-results.json").read_text())["classes"]
    cases=[(m,h,ms) for m in d["modalities"] for h in d["rates_hz"] for ms in d["transport_ms"]]
    cases.extend((m,10,20) for m in d["controls"])
    outputs={}
    for m,h,ms in cases:
        tag=f"{m}-{h}-{ms}"
        records=[];pooled=[]
        for r in d["clips"]:
            path=root/r["clip_id"]/tag
            cache=path/"metrics.json"
            if not cache.is_file():
                write_json(cache,assess(path))
            quality=json.loads(cache.read_text())
            log=json.loads((path/"vision/controller.json").read_text())
            assert abs(1/log["imu_period_s"]-h)<1e-8 and abs(log["imu_delay_s"]*1000-ms)<1e-8
            ages=[];wait=[];on_time=0
            for row in log["rows"]:
                phase=next(k for k,z in phases.items() if z["range"][0]<=row["frame_id"]<=z["range"][1])
                age=(row["used_s"]-row["center_s"])*1000 if row["used_s"] is not None else np.inf
                ages.append(age)
                wait.append((row["cutoff_s"]-row["ready_s"])*1000)
                on_time+=int(age<=limits[phase]["verified_age_ms"]+1e-8)
            records.append({"clip":r["clip_id"],"n":len(ages),"used":quality["n_used"],"on_time":on_time,
                            "p95_age_ms":quality["all_p95_age_ms"],"wait_p95_ms":float(np.quantile(wait,.95,method="inverted_cdf")),
                            "images":quality["live_camera"]["output"]})
            pooled.extend(ages)
        q=np.quantile(pooled,.95,method="inverted_cdf")
        outputs[tag]={"mode":m,"rate_hz":h,"transport_ms":ms,"n":len(pooled),
                      "p95_age_ms":float(q) if np.isfinite(q) else None,
                      "fraction_by_action_deadline":sum(r["on_time"] for r in records)/len(pooled),
                      "mean_route_epe_px192":float(np.mean([r["images"]["endpoint_px_at_192"] for r in records])),
                      "mean_route_psnr_db":float(np.mean([r["images"]["mean_frame_psnr_db"] for r in records])),
                      "routes":records}
    return outputs


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("root",type=Path);args=p.parse_args()
    cv2.setNumThreads(1)
    result=table(args.root)
    write_json(args.root/"results.json",{"domain":"PhysX 200Hz, 50Hz policy, 30FPS GS20, three reused mechanism trajectories",
                  "exposure_ms":20,"arms":result})
