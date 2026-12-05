"""Independent route-level verification for all joint-package-transfer trials."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from math import comb
import json
import subprocess
import sys
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parent
JOINT = ROOT.parent / "north-star-phase-edge-joint-v1"
sys.path.insert(0, str(JOINT))
import independent_joint as j
from head_witness import check_head, hits

p = j.p
D = p.a.read(ROOT / "design.json")
ARMS = ("S0", "E6")


def supply(spec, branch, arm, kind):
    folder = ROOT / "cases" / f"{spec['clip_id']}-{branch}-{arm}-{kind}"
    vis = folder / "vision"
    cam = p.a.read(vis / "camera.json")
    paths = [Path(j.mixture.__file__), Path(j.lamp_detector.__file__)]
    if arm == "E6":
        paths.extend(
            [
                Path(j.pixel_detector.__file__),
                Path(j.edge.__file__),
                p.OLD / "threshold.json",
            ]
        )
    expected = {q.name: j.digest(q) for q in paths}
    assert (
        cam["classifier_sources"] == expected
        and cam["detector"] == arm
        and cam["base_rgb_detector_sha256"] == expected["mixture.py"]
    )
    assert (
        cam["rgb_detector_sha256"]
        == expected["mixture.py" if arm == "S0" else "pixel_detector.py"]
    )
    assert cam["detector_threshold"] == (None if arm == "S0" else j.TH)
    cls = j.MixtureDetector if arm == "S0" else lambda: j.PixelDetector(j.TH)
    start = len(hits)
    with (
        patch.object(p, "ROOT", ROOT),
        patch.object(p, "D", D),
        patch.object(p, "MixtureDetector", cls),
        patch.object(p.a, "certified_snapshot", check_head),
    ):
        result, st = p.live(spec, branch, arm, kind)
    result["head_witness"] = hits[start:]
    with np.load(vis / "camera.npz") as f:
        rgb = f["enhanced_rgb"]
    base = j.MixtureDetector()
    edge = j.PixelDetector(j.TH)
    shadow = []
    for i, img in enumerate(rgb):
        b = base(img)
        z = edge(img)
        assert (
            edge.capture.calls == i + 1
            and edge.capture.last == b
            and z["base"] == b["decision"]
        )
        decision = b if arm == "S0" else z
        assert all(cam["frames"][i][k] == v for k, v in decision.items())
        shadow.append(
            dict(
                frame=i,
                mixture=b["decision"],
                edge=z["decision"],
                score=z["score"],
                anchor=z["anchor_frame"],
                red=z["red_component_px"],
                green=z["green_component_px"],
            )
        )
    result["shadow"] = shadow
    return result, st


def repeated_dose(spec, branch, dose):
    folder = ROOT / "clock" / f"{spec['clip_id']}-{branch}-{dose}"
    with patch.object(p.v, "ROOT", ROOT), patch.object(p.v, "D", D):
        rec, st = p.v.calibration(spec, branch, dose)
    bus = p.a.read(folder / "bus.json")
    p.a.channel(bus, "S", branch)
    with np.load(folder / "actual-actions.npz") as ff:
        ath = (
            ff["applied_host_monotonic_s"] if "applied_host_monotonic_s" in ff else None
        )
        written_wall = [
            b["host_monotonic_s"] for b in bus["events"] if b["kind"] == "motor_written"
        ]
        assert np.all(np.diff(written_wall) > 0)
        if ath is not None:
            assert np.all(np.diff(ath) > 0)
        for b in bus["events"]:
            if b["kind"] == "motor_written":
                k = round(b["sim_s"] * 50)
                p.near(b["actual_body"], st["cmd"][k])
                if ath is not None:
                    p.near(b["host_monotonic_s"], ath[k])
                assert b["actor_sha256"] == p.a.sha(st["act"][k]) and b[
                    "joint_sha256"
                ] == p.a.sha(st["jt"][k])
    k_ = len(hits)
    try:
        with patch.object(p.a, "certified_snapshot", check_head):
            rec["geometry"] = p.a.geometry(folder, st["t"], st["cp"], st["cq"])
    except Exception:
        rec["geometry_error"] = traceback.format_exc()
    rec["head_witness"] = hits[k_:]
    return rec, st


def action_summary(result, st, other, deadline):
    actual = result["response"]
    same_cam_rows = other["rows"]
    same_cmd = np.all(st["cmd"] == other["cmd"], axis=1)
    first_div = np.flatnonzero(~same_cmd)
    cut = st["at"][first_div[0]] if len(first_div) else st["t"][-1]
    nominal = deadline / 50.0
    twin_valid = []
    diff = []
    through = []
    for l, r in zip(st["rows"], same_cam_rows, strict=True):
        if max(l["close_s"], r["close_s"]) > cut + 1e-9:
            continue
        assert l["exposure_ms"] == r["exposure_ms"] and l["center_s"] == r["center_s"]
        id_ = l["frame_id"]
        twin_valid.append(id_)
        if l["raw_sha"] != r["raw_sha"] or l["enhanced_sha"] != r["enhanced_sha"]:
            diff.append(id_)
        if max(l["complete_native_s"], r["complete_native_s"]) <= nominal + 1e-9:
            through.append(id_)
    return dict(
        shared_motion_until_s=float(cut),
        all_matching_commands=bool(not len(first_div)),
        coincident_acquisitions=len(twin_valid),
        diff_raw_or_enhanced=diff,
        through_deadline_ready=len(through),
        different_through_deadline=[i for i in diff if i in through],
        actual_first_frame=None if actual is None else actual["frame"],
    )


def group(route_branch):
    p.cv2.setNumThreads(1)
    route, branch = route_branch
    spec = dict(next(z for z in D["clips"] if z["clip_id"] == route))
    spec["signal_frame"] = spec["nominal_cue_frame"]
    cue = spec["signal_s"]
    cases = {}
    states = {}
    for arm in ARMS:
        for kind in ("stop", "go"):
            key = arm + "/" + kind
            cases[key], states[key] = supply(spec, branch, arm, kind)
    pairs = {}
    for x, y in combinations(states, 2):
        a_, k = x.split("/")
        b_, m = y.split("/")
        pairs[x + ":" + y] = p.prefix(
            states[x], states[y], True, a_ == b_, k == m, cue, a_ == b_
        )
    cal = []
    matched = {}
    for dose in D["calibration_doses_ms"]:
        cr, st = repeated_dose(spec, branch, dose)
        for key, z in cases.items():
            tick = z["response"]["tick"] if z["response"] else None
            if tick == cr["tick"]:
                assert p.prefix(st, states[key], False, False, False, cue)[
                    "all_motor_equal"
                ]
                matched[key] = dose
        cal.append(cr)
    base = cal[0]["advance_m"]
    bad = next(
        (i for i, z in enumerate(cal[:-1]) if z["advance_m"] - base > 0.05 + 1e-9),
        len(cal) - 1,
    )
    deadline = cal[bad - 1]["tick"]
    omit = cal[-1]["advance_m"] - base
    physical_ok = not any("geometry_error" in z for z in cal)
    for key, z in cases.items():
        arm, kind = key.split("/")
        stop = z["response"]
        i = stop["frame"] if stop else None
        valid = bool(
            stop
            and not z["early_false"]
            and z["probed"][str(i)]["red_visible_samples"] > 0
        )
        z.update(
            correct=valid if kind == "stop" else not z["early_false"],
            matched_dose=matched.get(key),
            excess_m=z["max_forward_m"] - base,
        )
        z["timely"] = bool(
            kind == "stop"
            and valid
            and physical_ok
            and key in matched
            and omit > 0.05
            and stop["tick"] <= deadline
            and z["excess_m"] <= 0.05 + 1e-9
        )
        if kind == "stop":
            z["distinguishability"] = action_summary(
                z, states[key], states[arm + "/go"], deadline
            )
    left = cases["S0/stop"]
    right = cases["E6/stop"]
    cross = pairs["S0/stop:E6/stop"]["physical_to_s"]
    shadows = {}
    for k, z in (("S0", left), ("E6", right)):
        rec = {}
        for name in ("mixture", "edge"):
            decision = next(
                (
                    r
                    for r in z["shadow"]
                    if r[name] == "stop"
                    and states[k + "/stop"]["rows"][r["frame"]]["close_s"]
                    <= cross + 1e-9
                ),
                None,
            )
            rec[name] = decision
        shadows[k] = rec
    return dict(
        route=route,
        branch=branch,
        speed=spec["speed"],
        cue_s=cue,
        phase_bin=spec["phase_bin"],
        physical_valid=physical_ok,
        omit_excess_m=omit,
        last_safe_tick=deadline,
        first_unsafe_tick=cal[bad]["tick"],
        baseline_m=base,
        calibration=cal,
        pairs=pairs,
        real=cases,
        shadow_to_first_fork=shadows,
    )


def safe_group(g):
    try:
        return group(g)
    except Exception:
        return dict(route=g[0], branch=g[1], error=traceback.format_exc())


def convert(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


def save(path, obj):
    path.write_text(json.dumps(obj, default=convert, indent=2, allow_nan=False) + "\n")


def main():
    paths = [ROOT / "cases" / "-".join(row) for row in D["order"]] + [
        ROOT / "clock" / "-".join(map(str, row)) for row in D["calibration"]
    ]
    assert len(paths) == len(set(paths)) == 192 and all(
        any((z / m).exists() for m in ("finished.txt", "failed.txt")) for z in paths
    )
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "independent-freeze.sha256"],
        cwd=ROOT,
        check=True,
    )
    known = (
        p.a.read(p.OLD / "design.json")["clips"]
        + p.a.read(p.a.ROOT / "design.json")["clips"]
    )
    assert all(
        not ({s["seed"] for s in D["clips"]} & {s[k] for s in known})
        and not ({s["scene_seed"] for s in D["clips"]} & {s[k] for s in known})
        for k in ("seed", "scene_seed")
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        allg = list(pool.map(safe_group, D["assignments"]))
    good = [g for g in allg if "error" not in g]
    yes = lambda g, k: g["real"][k + "/stop"]["timely"]
    pos = [g for g in good if yes(g, "E6") and not yes(g, "S0")]
    neg = [g for g in good if yes(g, "S0") and not yes(g, "E6")]
    n = len(neg) + len(pos)
    probability = sum(comb(n, k) for k in range(len(pos), n + 1)) / 2**n
    ag = {}
    for arm in ARMS:
        stop = [g["real"][arm + "/stop"] for g in good]
        go = [g["real"][arm + "/go"] for g in good]
        seq = stop + go
        ag[arm] = dict(
            assigned=24,
            correct=sum(z["correct"] for z in stop),
            timely=sum(z["timely"] for z in stop),
            false_go=sum(not z["correct"] for z in go),
            false_go_frames=sum(len(z["early_false"]) for z in go),
            acks=sum(z["complete_acks"] for z in seq),
            latency={
                f: p.aggs(seq, f)
                for f in (
                    "own_observed_ms",
                    "own_scheduled_ms",
                    "zero_observed_ms",
                    "zero_scheduled_ms",
                )
            }
            if seq
            else {},
        )
    out = dict(
        planned_flows=48,
        planned_doses=144,
        route_denominator=12,
        valid_audited=sum(g["physical_valid"] for g in good),
        arms=ag,
        gained=[g["route"] for g in pos],
        lost=[g["route"] for g in neg],
        sign_one_sided=probability if len(good) == 12 else None,
        groups=allg,
    )
    save(ROOT / "independent-result.json", out)
    print({k: v for k, v in out.items() if k != "groups"}, flush=True)
    for g in allg:
        if "error" in g:
            print(g["route"], g["error"], flush=True)
    return 0 if out["valid_audited"] == 12 else 1


if __name__ == "__main__":
    sys.exit(main())
