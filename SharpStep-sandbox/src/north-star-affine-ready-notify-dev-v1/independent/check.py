"""Verify native action timing and point geometry using raw Go2 motor and camera traces."""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def read(path):
    return json.loads(path.read_text())


def rank95(values):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * .95) - 1]


def measure(case, scores, parameters):
    log = read(case / "events.json")
    ready_mode = "-ready-" in case.name
    frames = log["frames"]
    assert [f["frame"] for f in frames] == list(range(72))
    previous_end = -math.inf
    if ready_mode:
        for f in frames:
            w = f["worker"]
            assert f["ready_host"] <= w["read_start"] <= w["start"] <= w["end"] <= w["published"]
            assert previous_end <= w["read_start"] and w["point"]["id"] == f["frame"]
            previous_end = w["published"]
    by_frame = {}
    discarded = set()
    for action in log["acts"]:
        frame = action["selected"]
        assert action["retired"] == action["released"][:-1]
        discarded.update(action["retired"])
        assert frame == (action["released"][-1] if action["released"] else None)
        if frame is not None:
            assert frame not in by_frame
            if ready_mode:
                worker = frames[frame]["worker"]
                assert worker["point"] == action["point"]
                assert worker["published"] == action["point_publish"] <= action["poll_host"]
            else:
                assert action["poll_host"] <= action["point_start"] <= action["point_end"] <= action["issued_host"]
            by_frame[frame] = action
    assert not by_frame.keys() & discarded
    with np.load(case / "actors.npz") as joint:
        turns = joint["body_request"][:, 2]
        ticks = joint["time_s"]
        targets = joint["joint_target"]
        assert targets.shape == (len(turns), 12)
    with np.load(case / "physics/trajectory.npz") as physics:
        t = physics["time_s"]
        xyz = physics["camera_position_m"][0].astype(float)
        q = Rotation.from_quat(physics["camera_orientation_wxyz"][0][:, [1, 2, 3, 0]])
        assert np.array_equal(physics["joint_target_issued_rad"][0, 1:], targets)
    with np.load(case / "wall-clock.npz") as clock:
        epoch = float(clock["epoch"])
    with np.load(case / "vision/motor-rgb.npz") as received:
        ids = received["frame_id"].tolist()
        assert ids == list(by_frame)
        with np.load(case / "vision/frames.npz") as vision:
            assert np.array_equal(received["rgb"], vision["enhanced"][ids])
    focus, cx, cy = (parameters[k] for k in ("wide_fx_px", "cx_px", "cy_px"))
    selected = next(a for a in by_frame.values() if a["point"] and a["point"]["mode"] == "assigned")
    ax, ay = selected["point"]["xy"]
    source_time = (selected["selected"] + .5) / 30
    p0 = np.array([np.interp(source_time, t, col) for col in xyz.T])
    ray = Slerp(t, q)(source_time).apply([1., (cx-ax)/focus, (cy-ay)/focus])
    # Independent world witness: the right rail is the plane y = -0.46 m.
    rail = read(case / "static-rail-witness.json")
    assert len(rail) >= 2 and all(w["hit"] and "right_near_rail" in w["path"] and abs(w["distance"]-.46) < 1e-5 for w in rail)
    world = p0 + ray * ((-.46 - p0[1]) / ray[1])
    assert np.linalg.norm(world-np.array(scores["anchor"]["exact_xyz"])) < 1e-6
    primary = []
    peak_uv_error = 0.
    for row in scores["rows"]:
        frame = row["frame_id"]
        a = by_frame.get(frame)
        age, error, timely = math.inf, None, False
        if a is not None:
            k = a["tick"]
            assert a["sim"] == ticks[k] and abs(turns[k]-a["yaw"]) < 1e-7
            assert a["poll_host"] <= a["issued_host"] <= a["applied_host"]
            age = 1000 * (a["applied_host"] - (epoch+(frame+.5)/30))
            assert abs(age-row["common_ms"]) < 1e-6
            index = round(ticks[k]*200)
            assert abs(t[index]-ticks[k]) < 1e-10
            local = q[index].inv().apply(world-xyz[index])
            if row["act_analytic_truth"] is not None:
                analytic = np.array([cx-focus*local[1]/local[0], cy-focus*local[2]/local[0]])
                delta = float(np.linalg.norm(analytic - row["act_analytic_truth"]))
                assert delta < 1e-5
                peak_uv_error = max(peak_uv_error, delta)
            if row["act_truth"] is not None and a["point"] and a["point"]["xy"] is not None:
                # The primary raster-based scorer owns occlusion and visibility.
                error = math.dist(a["point"]["xy"], row["act_truth"])
                assert abs(error - row["act_error_px"]) < 1e-6
                timely = age <= 1000/30 and error <= 1.5
        else:
            assert row["common_ms"] is None and row["act_error_px"] is None
        if frame < 60:
            primary.append((age, error, timely))
    assert len(primary) == 60
    return primary, peak_uv_error, sorted(discarded)


def summary(rows):
    errors = [error for _, error, _ in rows if error is not None]
    age95 = rank95([age for age, _, _ in rows])
    return dict(planned=len(rows), received=sum(math.isfinite(age) for age, _, _ in rows),
                comparable=len(errors), p95_common_ms=age95 if math.isfinite(age95) else None,
                act_mean_px=sum(errors)/len(errors) if errors else None,
                correct=sum(e<=1.5 for e in errors), correct_and_within_period=sum(ok for _, _, ok in rows))


def run(root):
    design = read(root / "design.json")
    grouped = defaultdict(list)
    cases = {}
    max_error = 0.
    for score in sorted((root/"scores").glob("*.json")):
        s = read(score)
        rows, peak, discarded = measure(root/"cases"/score.stem, s, design)
        max_error = max(max_error, peak)
        cases[score.stem] = dict(summary(rows), retired_72=discarded)
        cohort = "new" if "fixed-point-new" in s["route"] else "known"
        schedule, method = score.stem.split("-")[-2:]
        grouped[(cohort, schedule + "-" + method)].extend(rows)
    assert len(cases) == 32 and len(grouped) == 8
    cohorts = {f"{k}/{arm}": summary(v) for (k,arm), v in sorted(grouped.items())}
    study = read(root/"results.json")
    for name, totals in cohorts.items():
        cohort, arm = name.split("/")
        original = study["totals"]["primary" if cohort == "new" else "earlier"][arm]
        assert totals["planned"] == original["n"] and totals["comparable"] == original["act_support"]
        assert totals["correct"] == original["correct_at_use"]
        assert totals["correct_and_within_period"] == original["correct_and_in_33ms"]
        assert math.isclose(totals["act_mean_px"], original["act_mae"], abs_tol=1e-10)
        assert math.isclose(totals["p95_common_ms"], original["p95_common_ms"], abs_tol=1e-9)
    return {"cases": cases, "cohorts": cohorts, "cohorts_matched": len(cohorts),
            "max_projection_difference_px": max_error}


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    print(json.dumps(run(root), indent=2, allow_nan=False))
