"""Secondary per-route check, using frozen route assignments and actual camera records."""
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent


def load(path):
    return json.loads(path.read_text())


def read_case(stem):
    score = load(RUN/"scores"/(stem+".json"))
    frames = load(RUN/"cases"/stem/"vision"/"camera.json")["frames"]
    assert all(row["frame_id"] == i for i, row in enumerate(frames))
    assert len(frames) == len(score["common_age_ms"]) == 102
    for age, row in zip(score["common_age_ms"], frames, strict=True):
        assert (age is not None) == (row["ack_native_s"] is not None)
    return score, frames


def p95(score):
    xs = [math.inf if entry is None else entry for entry in score["common_age_ms"]]
    return float(np.quantile(xs, .95, method="inverted_cdf"))


def extract(a, b, a_frames, b_frames, comparator):
    actual_fork = a["hashes"] != b["hashes"]
    if actual_fork:
        acts = [(v["stop"] or {}).get("tick") for v in (a, b)]
        assert acts[0] != acts[1]
        fork_s = min(i for i in acts if i is not None) / 50
        common = [i for i,(x,y) in enumerate(zip(a_frames,b_frames,strict=True))
                  if max(x["close_s"],y["close_s"]) < fork_s-1e-9]
    else:
        common = list(range(len(a_frames)))
    assert common == list(range(len(common))) and common
    sums = {"epe": 0., "retention": 0.}
    windows = 0
    empty = 0
    supports = 0
    for x,y in zip(a["video"]["windows"], b["video"]["windows"], strict=True):
        assert x["first"] == y["first"] and x["tail"] == y["tail"]
        if x["tail"] or x["first"]+11 >= len(common):
            continue
        assert x["reference_sha"] == y["reference_sha"] and x["eligible"] == y["eligible"]
        windows += 1
        n = x["eligible"]
        if not n:
            empty += 1
            continue
        supports += n
        for metric in sums:
            sums[metric] += n * (y["scores"]["available"][metric]-x["scores"]["available"][metric])
    epe = -sums["epe"]/supports if supports else None
    ret = sums["retention"]/supports if supports else None
    qa = a["video"]["quality_by_frame"]["available"]
    qb = b["video"]["quality_by_frame"]["available"]
    psnrs = [float(np.mean([qb[key][i]-qa[key][i] for i in common])) for key in ("full_db", "crop_db")]
    first, second = p95(a), p95(b)
    gain = first-second if math.isfinite(first) and math.isfinite(second) else None
    primary = comparator=="R8"
    checks = dict(full=psnrs[0]>0 if primary else psnrs[0]>=-.1,
                  crop=psnrs[1]>0 if primary else psnrs[1]>=-.1,
                  track=epe is not None and epe >= (-.020 if primary else .020),
                  retention=ret is not None and ret >= -.03,
                  relative_age=gain is not None and gain >= (-1. if primary else 5.),
                  abs_age=second <= 1000/30)
    return dict(comparator=comparator,common_frames=len(common),common_windows=windows,
                no_visible_near_support_windows=empty,common_endpoints=supports,
                changed_physical_action=actual_fork, full_db=psnrs[0],crop_db=psnrs[1],
                track_gain_px192=epe,retention_gain=ret,age_gain_ms=gain,
                candidate_p95_ms=second if math.isfinite(second) else None,
                checks=checks,pass_all=all(checks.values()),psnr_half_db=min(psnrs)>=.5)


def main():
    d = load(RUN/"design.json")
    rows = []
    for clip in d["clips"]:
        state=clip["clip_id"]
        turn=dict(d["assignments"])[state]
        transition="dark_to_bright" if clip["light_before"]<clip["light_after"] else "bright_to_dark"
        for cue in ("stop","go"):
            candidate,fc=read_case(f"{state}-{turn}-F8-{cue}")
            for comp in ("R8","L"):
                base,fb=read_case(f"{state}-{turn}-{comp}-{cue}")
                stats=extract(base,candidate,fb,fc,comp)
                rows.append(dict(state=state, turn=turn, light=transition, cue=cue, **stats))
    out={"routes":len(d["clips"]),"rows":rows,"summary":{}}
    for comp in ("R8","L"):
        for cue in ("stop","go"):
            block=[r for r in rows if r["comparator"]==comp and r["cue"]==cue]
            summary={k:sum(r["checks"][k] for r in block) for k in block[0]["checks"]}
            summary["joint"]=sum(r["pass_all"] for r in block)
            summary["both_psnr_minimum_half_db"]=sum(r["psnr_half_db"] for r in block)
            summary["changed_physical_action"]=sum(r["changed_physical_action"] for r in block)
            summary["no_reference_window"]=sum(r["no_visible_near_support_windows"] for r in block)
            summary["common_frames"]=sum(r["common_frames"] for r in block)
            summary["common_endpoints"]=sum(r["common_endpoints"] for r in block)
            summary["n"]=len(block)
            summary["by_stratum"]={f"{turn}/{light}":[sum(r["pass_all"] for r in block if r["turn"]==turn and r["light"]==light),
                                                      sum(r["turn"]==turn and r["light"]==light for r in block)]
                                   for turn in ("left","right") for light in ("dark_to_bright","bright_to_dark")}
            out["summary"][comp+"/"+cue]=summary
    (HERE/"routes.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    fields=list(rows[0]);fields.remove("checks")
    with (HERE/"routes.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields+list(rows[0]["checks"]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k:row[k] for k in fields},**row["checks"]})


if __name__=="__main__":
    main()
