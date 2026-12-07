"""Independently check every published visual action, source epoch and camera clearance."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from render import write_json
from validate_clearance import intersect_segments


def audit(trial):
    meta=json.loads((trial/"physics/metadata.json").read_text())
    events=json.loads((trial/"vision/controller.json").read_text())
    clock=events["rows"]
    ids=[r["frame_id"] for r in events["applied"]]
    assert len(set(ids))==len(ids) and not meta["reset_environments"]
    with np.load(trial/"physics/trajectory.npz") as f:
        poses=f["camera_position_m"][0]
        ticks=f["body_command_policy_use_s"]
        xyz=(poses-events["scene"]["world_origin_m"])@events["scene"]["scene_to_world_R"]
        clashes=[]
        for box in events["scene"]["objects"]:
            hit=intersect_segments(xyz,np.asarray(box["min_m"])-.01,np.asarray(box["max_m"])+.01)
            if np.any(hit):clashes.append(box["id"])
        body=f["body_command_m_s_rad_s"][0]
        np.testing.assert_array_equal(ticks,f["joint_target_applied_s"])
        for row,frame in zip(clock,range(events["frame_count"])):
            assert row["frame_id"]==frame and (row["used_s"] is not None)==(frame in ids)
            t=row["used_s"]
            if t is not None:
                idx=np.flatnonzero(abs(ticks-t)<1.e-8)
                assert len(idx)==1 and abs(body[idx[0],2]-row["yaw_command_rad_s"])<1.e-6
            if row["imu_measured_s"] is not None and "imu_delay_s" in events:
                assert row["imu_measured_s"]+events["imu_delay_s"]<=row["cutoff_s"]+1.e-8
    with np.load(trial/"vision/frames.npz") as f:
        n=len(f["origin"])
        assert len(clock)==n and f["raw"].shape==(n,216,384,3) and f["raw"].dtype==np.uint8
        assert f["target"].shape==f["output"].shape==f["raw"].shape
        assert np.all(f["depth_z_m"]>0) and np.isfinite(f["depth_z_m"]).all()
    return {"frames":n,"used":len(ids),"reset_events":len(meta["reset_environments"]),
            "camera_clearance_violations":clashes,"seed":meta["seed"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("root",type=Path);args=p.parse_args()
    d=json.loads((args.root/"design.json").read_text())
    trials={}
    for clip in d["clips"]:
        for light in d["lights"]:
            for capture,post in d["arms"]:
                key=f'{clip["clip_id"]}/{light}/{capture}-{post}'
                trials[key]=audit(args.root/key)
                assert trials[key]["seed"]==clip["seed"]
    violations={k:v["camera_clearance_violations"] for k,v in trials.items() if v["camera_clearance_violations"]}
    write_json(args.root/"implementation-audit.json",{"n_treatments":len(trials),
        "n_routes":len(set(r["seed"] for r in trials.values())),
        "n_planned":sum(r["frames"] for r in trials.values()),"n_used":sum(r["used"] for r in trials.values()),
        "clearance_violations":violations, "passed":not violations,
        "scope":"Optical center, sensor timing, shape and applied-action joins. Visual objects are static rendered geometry. Body collidability is not asserted.",
        "trials":trials})
