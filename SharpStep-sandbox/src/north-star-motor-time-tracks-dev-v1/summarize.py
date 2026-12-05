"""Route-balanced, paired estimates over the recorded action times."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student


def summary(values):
    x = np.asarray(values)
    margin = student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return {"mean":float(x.mean()),"ci95":[float(x.mean()-margin),float(x.mean()+margin)]}


def main(scores):
    data = [json.loads(p.read_text()) for p in sorted(scores.glob("*.json"))]
    assert len(data)==36
    routes = sorted({x["case"].rsplit("-",1)[0] for x in data})
    frames = [f for d in data for f in d["rows"]]
    modes = list(frames[0]["metrics"])
    report = {"routes":len(routes),"recorded_rgb":len(frames),"actual_12d":len(frames),
              "period_timely":sum(f["scheduled_within_period"] for f in frames),
              "strict_telemetry_feature_checks":sum(d["verified_sensor_lag_uses"] for d in data),
              "opportunities":sum(f["eligible"] for f in frames),
              "visible_at_action":sum(f["visible_at_motor"] for f in frames),
              "valid_at_action":sum(f["valid_flow"] for f in frames),
              "actual_sim_age_ms":sorted({round(1000*(f["motor_s"]-f["center_s"]),6) for f in frames}),
              "first_frame_ids":[36,47],"methods":{},"gains":{}}
    stats={}
    for phase in ("all","last","after_initialization"):
        values={}
        for mode in modes:
            blocks=[]
            for route in routes:
                branches=[d for d in data if d["case"].startswith(route+"-")]
                assert len(branches)==3
                per_branch=[]
                for case in branches:
                    frs={"all":case["rows"],"last":case["rows"][-1:],"after_initialization":case["rows"][1:]}[phase]
                    per_branch.append(np.mean([[f["metrics"][mode]["epe"],
                                                f["metrics"][mode]["uncapped_valid_epe"],
                                                f["metrics"][mode]["within_075"]/f["visible_at_motor"]]
                                               for f in frs],axis=0))
                blocks.append(np.mean(per_branch,axis=0))
            values[mode]=np.array(blocks)
        report["methods"][phase]={k:{metric:summary(v[:,i]) for i,metric in enumerate(("epe","uncapped_valid_epe","within_075"))}
                                 for k,v in values.items()}
        stats[phase]={k:dict(zip(routes,v[:,0].tolist())) for k,v in values.items()}
        contrasts={}
        pairs = [("hold","visual_velocity"),("hold","S"),("visual_velocity","S"),("hold","J"),
                         ("J","S"),("S","SJ"),("hold","truth_pose_fixed_depth"),("hold","truth_pose_depth")]
        if "visual_SJ" in modes:
            pairs.extend([("visual_velocity","visual_S"),("visual_velocity","visual_SJ"),("visual_S","visual_SJ")])
        for base,arm in pairs:
            gains=values[base][:,0]-values[arm][:,0]
            contrasts[f"{arm}_vs_{base}"]={**summary(gains),"route_gains":dict(zip(routes,gains.tolist()))}
        report["gains"][phase]=contrasts
    report["by_route_epe"]=stats
    report["registered_native_gate"]=report["gains"]["all"]["SJ_vs_S"]["ci95"][0]>=.020
    if "visual_SJ" in modes:
        margin = report["gains"]["all"]
        report["fusion_gate"] = all(margin[k]["ci95"][0]>=.020 for k in ("visual_SJ_vs_visual_S", "visual_SJ_vs_visual_velocity"))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(main(args.scores),indent=2,allow_nan=False)+"\n")
