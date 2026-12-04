"""Validate native sensor samples and compare reached actuator ticks at 200 and 1000 Hz."""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from render import write_json
from score_visual_servo import assess
from validate_clearance import intersect_segments


def main(root):
    d=json.loads((root/"registration.json").read_text())
    output={}
    for hz in d["physics_clocks"]:
        rows={}
        for arm in d["arms"]:
            records=[];ages=[]
            for c in d["clips"]:
                trial=root/f"rate-{hz}"/c["clip_id"]/arm
                saved=trial/"metrics.json"
                if not saved.exists():
                    write_json(saved,assess(trial))
                a=json.loads(saved.read_text())
                log=json.loads((trial/"vision/controller.json").read_text())
                with np.load(trial/"physics/trajectory.npz") as data:
                    ts=data["time_s"];gyro=data["imu"][0,:,:3];poses=data["camera_position_m"][0]
                    np.testing.assert_allclose(np.diff(ts),1/hz,atol=1e-10)
                    np.testing.assert_allclose(np.diff(data["joint_target_applied_s"]),.020,atol=1e-10)
                    assert len(ts)==round(d["duration_s"]*hz)+1
                    unique_transitions=int(np.any(np.diff(gyro,axis=0)!=0,axis=1).sum())
                    assert unique_transitions>.99*(len(ts)-1)
                    xyz=(poses-log["scene"]["world_origin_m"])@log["scene"]["scene_to_world_R"]
                    clipped=[b["id"] for b in log["scene"]["objects"] if intersect_segments(
                        xyz,np.array(b["min_m"])-.01,np.array(b["max_m"])+.01).any()]
                assert not clipped
                records.append({"clip":c["clip_id"],"seed":c["seed"],"gyro_native_samples":len(ts),
                    "changing_gyro_transitions":unique_transitions,"n":a["n_intended"],"n_used":a["n_used"],
                    "route_p95_age_ms":a["all_p95_age_ms"],"quality":a["live_camera"]["output"]})
                ages.extend((r["used_s"]-r["center_s"])*1000 if r["used_s"] is not None else np.inf for r in log["rows"])
            q=np.quantile(ages,.95,method="inverted_cdf")
            rows[arm]={"scheduled":len(ages),"p95_age_ms":float(q) if np.isfinite(q) else None,
                    "within_33ms":int(np.sum(np.array(ages)<=1000/30+1e-8)),
                    "used":sum(r["n_used"] for r in records),
                    "mean_route_psnr_db":float(np.mean([r["quality"]["mean_frame_psnr_db"] for r in records])),
                    "mean_route_epe_px192":float(np.mean([r["quality"]["endpoint_px_at_192"] for r in records])),
                    "routes":records}
        output[hz]=rows
    write_json(root/"results.json",{"scope":"actual separately simulated 200Hz and 1kHz physics, three fresh seeds",
                      "action_deadline":"requires separate calibration at the changed physics clock",
                      "conditions":output})


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("root",type=Path);cv2.setNumThreads(1);main(p.parse_args().root)
