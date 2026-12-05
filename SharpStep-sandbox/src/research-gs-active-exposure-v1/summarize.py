"""Aggregate the preregistered TRAIN capture factorial at trajectory level."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
REG = json.loads((OUT/"registration.json").read_text())
POST = ("sensors","sensors_body")
PAIRS = {
    "pre_at_sensor_post": ("sensors_body/sensors", "sensors/sensors"),
    "pre_at_command_post": ("sensors_body/sensors_body", "sensors/sensors_body"),
    "post_at_sensor_pre": ("sensors/sensors_body", "sensors/sensors"),
    "post_at_command_pre": ("sensors_body/sensors_body", "sensors_body/sensors"),
    "combined": ("sensors_body/sensors_body", "sensors/sensors"),
    "combined_vs_fixed_at_same_post": ("sensors_body/sensors_body", "fixed/sensors_body"),
    "capture_raw_vs_fixed": ("sensors_body/raw", "fixed/raw"),
    "oracle_raw_headroom_over_fixed": ("oracle_raw_only/raw", "fixed/raw"),
    "net_vs_raw_at_full_pre": ("sensors_body/sensors_body", "sensors_body/raw"),
}
METRICS = ("psnr_db","endpoint_px192","retention_pp")


def clip_light(windows):
    area = sum(w["n_sharp_eligible"] for w in windows)
    raw = {}
    for cell in windows[0]["cells"]:
        stats = [w["cells"][cell] for w in windows]
        raw[cell] = {"psnr_db":float(np.mean([v for s in stats for v in s["frame_psnr_db"]])),
                     "endpoint_px192":sum(s["error_sum_px192"] for s in stats)/area if area else None,
                     "retention_pp":100*sum(s["retained"] for s in stats)/area if area else None}
    effects = {}
    for name,(a,b) in PAIRS.items():
        effects[name] = {m: ((raw[a][m]-raw[b][m]) * (-1 if m=="endpoint_px192" else 1))
                         if raw[a][m] is not None else None for m in METRICS}
    effects["interaction"] = {m:(effects["pre_at_command_post"][m]-effects["pre_at_sensor_post"][m])
                             if effects["pre_at_command_post"][m] is not None else None for m in METRICS}
    counts = {}
    for pre in windows[0]["shutters_ms"]:
        counts[pre] = dict(Counter(ms for w in windows for ms in w["shutters_ms"][pre][2:]))
    changed = sum(sum(a!=b for a,b in zip(w["shutters_ms"]["sensors"][2:],w["shutters_ms"]["sensors_body"][2:])) for w in windows)
    bounds = [max(w[k] for w in windows) for k in ("max_pre_prefix_diff", "max_post_prefix_diff")]
    return {"eligible":area, "eligible_by_window":[w["n_sharp_eligible"] for w in windows],"cells":raw,
            "effects_positive_favorable":effects,"shutter_counts":counts,"pre_decisions_changed":changed,
            "pre_prefix_diff":bounds[0],"post_prefix_diff":bounds[1]}


def intervals(values, indices):
    values=np.array([np.nan if v is None else v for v in values])
    finite = np.isfinite(values)
    if not finite.any():
        return {"mean":None,"ci95":None,"groups":0}
    result = {"mean":float(values[finite].mean()),"ci95":None,"groups":int(finite.sum())}
    if finite.all():
        result["ci95"] = np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist()
    return result


def main():
    clips = [json.loads((OUT/f"clip-{k}.json").read_text()) for k in REG["clip_ids"]]
    assert len(set(c["group"] for c in clips))==6 and all(c["split"]=="train" for c in clips)
    ids = np.random.default_rng(61861).integers(0,6,(10000,6))
    by_light = {}
    for light in REG["light_electrons_at_8ms"]:
        per={}
        for c in clips:
            windows=[w for w in c["windows_by_light"] if w["light"]==light]
            assert [w["frame_ids"][0] for w in windows]==REG["window_start_frame_ids"]
            per[c["clip_id"]]=clip_light(windows)
        contrasts = {}
        for name in list(PAIRS)+["interaction"]:
            stats = {m:intervals([v["effects_positive_favorable"][name][m] for v in per.values()],ids)
                     for m in METRICS}
            if name in ("pre_at_sensor_post","pre_at_command_post","combined","combined_vs_fixed_at_same_post",
                        "post_at_sensor_pre","post_at_command_pre"):
                if stats["endpoint_px192"]["ci95"] is None:
                    decision = "inconclusive_tracking_support"
                elif name.startswith("pre_at") and not sum(v["pre_decisions_changed"] for v in per.values()):
                    decision = "no_pre_decision_change"
                else:
                    passed = (stats["endpoint_px192"]["ci95"][0]>=.020 and
                              stats["retention_pp"]["ci95"][0]>=-3 and stats["psnr_db"]["ci95"][0]>=-.1)
                    decision = "eligible_for_replication" if passed else "threshold_not_reached"
                stats["development_gate"]=decision
            contrasts[name]=stats
        aggregate = {cell:{m:intervals([v["cells"][cell][m] for v in per.values()],ids)["mean"] for m in METRICS}
                    for cell in next(iter(per.values()))["cells"]}
        by_light[str(light)] = {"eligible":sum(v["eligible"] for v in per.values()),"eligible_by_group":{k:v["eligible"] for k,v in per.items()},
                                "scored_frames":144,"pre_decisions_changed":sum(v["pre_decisions_changed"] for v in per.values()),
                                "actions_ms":{p:dict(sum((Counter(v["shutter_counts"][p]) for v in per.values()),Counter()))
                                              for p in next(iter(per.values()))["shutter_counts"]},
                                "max_pre_prefix_diff":max(v["pre_prefix_diff"] for v in per.values()),
                                "max_post_prefix_diff":max(v["post_prefix_diff"] for v in per.values()),
                                "absolute_trajectory_means":aggregate,"paired_contrasts_positive_favorable":contrasts,"by_trajectory":per}
    output = {"study":"TRAIN-only global shutter exposure transfer", "unique_frame_centers_scored":144,
              "frame_light_conditions":432, "group_ids":[c["group"] for c in clips],
              "ci":"Paired percentile bootstrap of 6 independent trajectories, 10000 draws at fixed seed 61861; descriptive without multiplicity correction. Absence of a qualifying interval means no replication claim.",
              "sign":"Positive favorable for every contrast; interaction is pre advantage with post command minus pre advantage without it.",
              "light":by_light}
    dest=OUT/"summary.json"
    dest.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    for light,g in by_light.items():
        print(light, g["eligible"], g["pre_decisions_changed"], g["paired_contrasts_positive_favorable"]["combined"])
    checksum=OUT/"result-sha256.txt"
    wrote=[OUT/f"clip-{k}.json" for k in REG["clip_ids"]]+[dest,Path(__file__)]
    checksum.write_text("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in wrote))


if __name__=="__main__":
    main()
