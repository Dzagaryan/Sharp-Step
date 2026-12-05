"""Substitute selected ground-truth pose coordinates to diagnose command-only projection error."""
import json
import os
import numpy as np

from run_pilot import (DATASETS, EVAL, OUT, RUNS, SPAN, SensorStream, body_pose,
                       command_stream, fit, load_rollouts, maneuver_windows, projected_pixels, read)


def main():
    train, test = [read(dataset / "manifest.json") for dataset in DATASETS]
    train["clips"] = [c for c in train["clips"] if c["split"] == "train"]
    assert {c["seed"] for c in train["clips"]} == {7401,7411,7421}
    assert {c["seed"] for c in test["clips"]} == {7462,7471,7481}
    params = fit(load_rollouts(DATASETS[0], RUNS, train, SPAN))
    eval_records = load_rollouts(EVAL, RUNS, test, SPAN)
    rows = []
    for key, record in eval_records.items():
        stream = command_stream(record)
        def estimate(delay_s):
            delivered = SensorStream(stream.signal, stream.measured_s, stream.reported_s, stream.delivered_s+delay_s)
            return body_pose(delivered, record["center"], record["ready"], record["lever"], params)
        current = estimate(0)
        truth = record["target"]
        estimates = {"B_native":current, "B_extra_delivery_60ms":estimate(.060),
                     "B_extra_delivery_1000ms":estimate(1), "zero_motion":np.zeros_like(current)}
        for name, columns in {"exact_planar_xy_yaw":[0,1,5], "exact_vertical_roll_pitch":[2,3,4],
                              "exact_translation":[0,1,2], "exact_rotation":[3,4,5]}.items():
            projected_pose = current.copy()
            projected_pose[...,columns] = truth[...,columns]
            estimates[name] = projected_pose
        clip = record["scenes"][0]
        windows = maneuver_windows(clip,RUNS,record["center"])
        indices = np.unique(np.concatenate([window[1] for window in windows])) if clip["profile"] != "steady" else []
        exact = projected_pixels(truth,1)
        for label, select in (("whole_clip",np.arange(len(truth))),("maneuver_0_250ms",indices)):
            if not len(select):
                continue
            pred_mse = {name:float(np.square(projected_pixels(pose,1)[select]-exact[select]).sum(axis=-1).mean())
                        for name,pose in estimates.items()}
            rows.append({"seed":key[0],"clip":clip["clip"],"group":label,"n":len(select),"mse":pred_mse})
    summary = {}
    for group in ("whole_clip","maneuver_0_250ms"):
        selected = [r for r in rows if r["group"] == group]
        by_seed = []
        for seed in sorted({r["seed"] for r in selected}):
            rs = [r for r in selected if r["seed"] == seed]
            by_seed.append({name:float(np.sqrt(np.average([r["mse"][name] for r in rs], weights=[r["n"] for r in rs])))
                            for name in rs[0]["mse"]})
        summary[group] = {"frames":sum(r["n"] for r in selected),
                          "rmse_px_192_at_1m":{name:float(np.mean([s[name] for s in by_seed])) for name in by_seed[0]}}
    result = {"scope":"Development diagnostic of center-relative coordinates in the camera local frame. Rotation components are rotation-vector coordinates. Ground-truth substitution is an offline oracle. Nonlinear projection makes the substitutions non-additive.",
              "summary":summary, "rows":rows}
    temp=OUT/f".motion-diagnosis.{os.getpid()}.json"
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    temp.replace(OUT/"motion-diagnosis.json")
    print(summary)


if __name__=="__main__":
    main()
