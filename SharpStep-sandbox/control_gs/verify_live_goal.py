"""Independently verify intended frames and report the registered estimand beside sensitivities."""
from pathlib import Path
import argparse
import json

import numpy as np

from analyze_live_goal import estimates,package,read_json
from render import write_json


def main(root):
    d=read_json(root/"design.json"); aud=read_json(root/"implementation-audit.json")
    v=read_json(root/"joint-verdict.json");s=read_json(root/"summary.json")
    n=d["frames"]; planned=n*len(d["clips"]); numbers={}
    assert aud["passed"] and len(aud["trials"])==len(d["clips"])*len(d["arms"])
    for cap,post in d["arms"]:
        name=cap+"-"+post
        counts=[]
        for r in d["clips"]:
            path=root/r["clip_id"]/str(d["lights"][0])/name
            log=read_json(path/"vision/controller.json"); camera=read_json(path/"vision/active-camera.json")
            assert len(log["rows"])==len(camera["frames"])==log["frame_count"]==n
            assert [row["frame_id"] for row in log["rows"]]==list(range(n))
            with np.load(path/"vision/frames.npz") as f:
                assert all(len(f[k])==n for k in ("raw","output","target","rotation","origin","depth_z_m","box_center_x"))
            counts.append(len(log["rows"]))
        numbers[name]=sum(counts)
        assert numbers[name]==planned==v["n_planned_frames_per_arm"]
    decisions=dict(v["gates"])
    frac=v["simultaneous_95"]["timeliness_margin_fraction"]
    if frac["lower"] is not None and frac["lower"]>=-1.e-8:
        decisions["timeliness_margin_fraction"]="supported_by_registered_bootstrap"
    if any(v["no_track_support"].values()):
        decisions["fastest_age_gain_ms"]="inconclusive_due_to_missing_tracking_support"
    direct={}
    metrics=v["metrics"]
    alternative=metrics["fixed8-photon_c"];candidate=metrics[v["primary"]]
    direct["adaptive_c_vs_same_fixed8_c"]={
        "epe_gain_px192":alternative["endpoint_px192"]-candidate["endpoint_px192"],
        "psnr_gain_db":candidate["psnr_db"]-alternative["psnr_db"],
        "retention_gain_fraction":candidate["retained_fraction"]-alternative["retained_fraction"],
        "p95_age_gain_ms":alternative["p95_age_ms"]-candidate["p95_age_ms"]}
    write_json(root/"design-verification.json",{"checked_frames_by_arm":numbers,"checked_treatments":len(aud["trials"]),
              "all_camera_and_RGB_lengths_match":True,"within_route_geometric_support":v["no_track_support"],
              "registered_bootstrap_frame_gates":decisions,"supplemental_route_all_success_lower":v["lower_probability_entire_route_on_time"],
              "comparisons_excluded_from_primary_family_descriptive":direct,"age_and_action_join_audit":"implementation-audit.json",
              "interpretation":"The prespecified trial uses the fraction of planned frames. The frozen scorer also reports an all-successful route sensitivity with an exact binomial bound; these are different estimands. A fixed8 C treatment is a mechanism comparison and is excluded from the sensor/RGB competitor set."})

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("root",type=Path);main(p.parse_args().root)
