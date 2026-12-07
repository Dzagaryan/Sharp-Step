"""Calibrate frame-age limits by intervening on one actual steering action per trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np

from render import write_json


def read(arm):
    log = json.loads((arm / "vision/controller.json").read_text())
    with np.load(arm / "vision/frames.npz") as f:
        bearing = f["box_center_x"]
    with np.load(arm / "physics/trajectory.npz") as f:
        ticks = f["joint_target_applied_s"]
        actuators = f["joint_target_issued_rad"][0]
        yaws = f["body_command_m_s_rad_s"][0,:,2]
    assert len(log["rows"]) == log["frame_count"]
    by_id = {r["frame_id"]:r for r in log["rows"]}
    for applied in log["applied"]:
        row = by_id[applied["frame_id"]]
        which = np.flatnonzero(np.abs(ticks - applied["t"]) < 1.e-8)
        assert len(which) == 1 and abs(yaws[which[0]] - applied["yaw"]) < 1.e-7
        assert row["status"] == "used" and row["used_s"] == applied["t"]
        assert row["output_s"] <= applied["t"] + 1.e-8
    return log, bearing, ticks, actuators


def compare(reference, arm, probe):
    log, bearing, ticks, actions = read(arm)
    base, target, base_ticks, base_actions = reference
    np.testing.assert_array_equal(ticks, base_ticks)
    rows = log["rows"]
    center = rows[probe]["center_s"]
    before = ticks < base["rows"][probe]["used_s"] - 1e-8
    prefix_dr = float(np.max(np.abs(actions[before] - base_actions[before])))
    prefix_rgb = float(np.max(np.abs(target[:probe+1] - bearing[:probe+1])))
    valid = np.isfinite(bearing).all() and np.isfinite(target).all()
    valid = valid and prefix_dr < 1e-5 and prefix_rgb < 1e-3 and rows[probe]["status"] == "used"
    assessed = np.array([row["center_s"] for row in rows])
    window = (assessed >= center-1.e-8) & (assessed <= center+.300+1.e-8)
    used = rows[probe]["used_s"]
    difference = float(np.max(np.abs(target[window] - bearing[window]))) if valid else None
    return {"trial":arm.name,"frame_id":probe,"valid":bool(valid),"prefix_actuator_max_rad":prefix_dr,
            "prefix_bearing_max_px":prefix_rgb,"achieved_age_ms":(used-center)*1000. if used is not None else None,
            "peak_physical_bearing_difference_px":difference,"pass":bool(valid and difference <= 4.)}


def calibrate(root, design):
    records = []
    classes = {}
    for name, phase in design["classes"].items():
        limits = []
        censored = []
        for route in (r for r in design["clips"] if r["split"] == "calibration"):
            folder = root / route["clip_id"]
            base = read(folder / "baseline")
            probe = phase["probe"]
            unchanged = compare(base, folder/"baseline", probe)
            trials = [unchanged] + [compare(base, folder/f"frame-{probe:02d}-age-{age:03d}", probe)
                                    for age in design["ages_ms"]]
            ok = []
            for row in trials:
                if not row["pass"]:
                    break
                ok.append(row["achieved_age_ms"])
            limits.append(max(ok) if ok else None)
            censored.append(len(ok) == len(trials))
            records.append({"phase":name,"clip":route["clip_id"],"trials":trials})
        bound = min(limits) if all(v is not None for v in limits) else None
        classes[name] = {"safe_age_ms":bound,"per_calibration_clip_ms":limits,
                         "all_right_censored":all(censored)}
    return {"units":"applied age from scheduled frame center in simulated ms","classes":classes,
            "tolerance_native_px":4,"routes":records}


def challenge(root, design):
    calibrated = json.loads((root/"calibrated-limits.json").read_text())
    result = {}
    for name, phase in design["classes"].items():
        bound = calibrated["classes"][name]["safe_age_ms"]
        trials = []
        if bound is not None:
            for route in (r for r in design["clips"] if r["split"] == "challenge"):
                folder = root / route["clip_id"]
                base = read(folder/"baseline")
                for probe in (phase["probe"],design["validation_extra_probe"][name]):
                    arms = list(folder.glob(f"frame-{probe:02d}-age-*"))
                    arms = [a for a in arms if a.is_dir()]
                    assert len(arms)==1, (folder, probe, arms)
                    row = compare(base, arms[0], probe)
                    row["clip"] = route["clip_id"]
                    row["within_requested_grid_limit"] = bool(row["achieved_age_ms"] is not None and
                                                               row["achieved_age_ms"] <= bound+1.e-6)
                    trials.append(row)
        verified = bool(trials and all(r["pass"] and r["within_requested_grid_limit"] for r in trials))
        result[name] = {"calibrated_age_ms":bound, "verified_age_ms":bound if verified else None,
                        "trials":trials}
    return {"classes":result, "verified_for_all_phases":all(r["verified_age_ms"] is not None for r in result.values())}


def policy(root, design):
    limits = json.loads((root/"challenge-results.json").read_text())
    policies = {}
    for mode in ("raw","sensor","sensor_wait25","commands","fusion"):
        rows = []
        for route in (r for r in design["clips"] if r["split"] == "challenge"):
            arm = "baseline" if mode == "raw" else mode+"-baseline"
            log = read(root/route["clip_id"]/arm)[0]
            latencies = []
            n_assessed = n_on_time = 0
            for row in log["rows"]:
                phase = next(name for name,p in design["classes"].items() if
                             p["range"][0] <= row["frame_id"] <= p["range"][1])
                limit = limits["classes"][phase]["verified_age_ms"]
                age = (row["used_s"]-row["center_s"])*1000 if row["used_s"] is not None else np.inf
                latencies.append(age)
                if limit is not None:
                    n_assessed+=1
                    n_on_time+=int(age<=limit+1.e-6)
            q = np.quantile(latencies,.95,method="inverted_cdf")
            rows.append({"seed":route["seed"],"scheduled_frames":len(latencies),"assessed_frames":n_assessed,
                         "on_time_frames":n_on_time,"p95_age_ms":float(q) if np.isfinite(q) else None,
                         "within_33ms":sum(float(z)<=1000/30+1e-8 for z in latencies)})
        totals = [sum(r[k] for r in rows) for k in ("scheduled_frames","assessed_frames","on_time_frames")]
        policies[mode] = {"routes":rows, "scheduled":totals[0], "assessed":totals[1],"on_time":totals[2],
                          "overall_fraction":totals[2]/totals[0] if totals[1]==totals[0] else None,
                          "on_time_lower_fraction_all_intended":totals[2]/totals[0]}
    return policies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--stage",choices=["calibration","challenge","policy"],required=True)
    args = parser.parse_args()
    design = json.loads((args.root/"design.json").read_text())
    compute, name = {"calibration":(calibrate,"calibrated-limits.json"),
                     "challenge":(challenge,"challenge-results.json"),"policy":(policy,"policy-results.json")}[args.stage]
    write_json(args.root/name, compute(args.root,design))
