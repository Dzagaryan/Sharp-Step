"""Project the visible target at exposure, requested, and actual motor times."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
LIVE = RUNS / "north-star-wide-adc-phase-live-dev-v1"
sys.path[:0] = [str(RUNS / "north-star-moving-target-deadline-dev-v1"),
                str(RUNS / "north-star-moving-target-anticipation-dev-v1")]
from policy import marker
from world import geometry, make_view


def read(path):
    return json.loads(path.read_text())


def collect(case, design, spec):
    source = LIVE / "cases" / case
    events = read(source / "events.json")
    scores = read(LIVE / "cases-scores" / (case + ".json"))
    cue = read(source / "material-witness.json")["native_s"]
    acts, frames = events["acts"], events["frames"]
    route, color, arm = case.rsplit("-", 2)
    with np.load(source / "physics/trajectory.npz") as z:
        t, pos, quat = z["time_s"], z["camera_position_m"][0], z["camera_orientation_wxyz"][0]
    rot = Slerp(t, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))
    with np.load(source / "physical-target.npz") as z:
        mt, target = z["time_s"], z["measured_xyz"]
    with np.load(source / "vision/motor-rgb.npz") as z:
        markers = {int(i):marker(rgb) for i,rgb in zip(z["frame_id"], z["rgb"], strict=True)}
    received = {a["selected"]:a for a in acts if a["selected"] is not None}
    assert set(received) == set(markers)
    for i, m in markers.items():
        assert received[i]["marker"] == (None if m is None else list(m))
    view = make_view(design, spec["scene_seed"])
    view.lens[:2] = design["wide_fx_px"]
    masks = {}

    def reference(stamp):
        if stamp not in masks:
            xyz = [np.interp(stamp, mt, col) for col in target.T]
            geometry(design, view, np.array(xyz))
            view.paint(np.array([np.interp(stamp, t, col) for col in pos.T]), rot(stamp).as_matrix())
            pixels = np.where(view.ids == 3)[1]
            masks[stamp] = (len(pixels), float(pixels.mean()) if len(pixels) else None)
        return masks[stamp]

    def error(m, stamp):
        if stamp is None:
            return None
        area, truth = reference(stamp)
        return abs(m[0] - truth) if area >= 25 and m is not None else None

    cohort = []
    for f in frames[:60]:
        i, own = f["frame"], f["center_s"]
        c = (i + .5) / 30
        if c >= cue - 1e-12:
            continue
        m = markers.get(i)
        used = received[i]["sim"] if i in received else None
        errs = {k:error(m, tt) for k,tt in (("own",own),("common",c),("use",used))}
        assert (errs["common"] is not None and errs["common"] <= 16) == scores["frames"][i]["correct"]
        assert (errs["own"] is not None and errs["own"] <= 16) == scores["frames"][i]["own_correct"]
        cohort.append(dict(frame=i, optical_center_s=own, common_s=c, applied_sim_s=used, error=errs))
    continuous = []
    previous = None
    for a in acts:
        if a["sim"] >= cue - 1e-12:
            break
        i = a["selected"]
        if i is not None and markers[i] is not None:
            previous = i
        err = error(markers.get(previous), a["sim"])
        continuous.append(dict(tick=a["tick"], source=previous, error=err))
    assert sum(f["error"]["common"] is not None and f["error"]["common"] <= 16 for f in cohort) == scores["correct_before"]
    return dict(case=case,route=route,color=color,arm=arm,cohort=cohort,continuous=continuous)


def stats(values):
    a = np.array([x for x in values if x is not None])
    return dict(total=len(values), supported=len(a), within_16=int((a<=16).sum()), median_px=float(np.median(a)),
                p95_px=float(np.quantile(a,.95,method="higher")))


def summarize(rows):
    output = {key:stats([f["error"][key] for row in rows for f in row["cohort"]])
              for key in ("own","common","use")}
    output["all_motor_ticks"] = stats([a["error"] for row in rows for a in row["continuous"]])
    return output


def main():
    cv2.setNumThreads(1)
    design = read(LIVE / "design.json")
    rows = [collect(f'{r["clip_id"]}-{color}-{arm}',design,r) for r in design["clips"]
            for color in ("red","green") for arm in design["arms"]]
    pooled = {arm:summarize([r for r in rows if r["arm"] == arm]) for arm in design["arms"]}
    by_route = {f'{spec["clip_id"]}/{arm}': summarize([r for r in rows if r["arm"] == arm and
                r["route"] == spec["clip_id"]]) for spec in design["clips"] for arm in design["arms"]}
    (HERE / "results.json").write_text(json.dumps(dict(pooled=pooled,by_route=by_route,rows=rows),
                                                  allow_nan=False,indent=2) + "\n")


if __name__ == "__main__":
    main()
