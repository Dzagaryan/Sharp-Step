"""Rebuild the material mask at the photographed centers and every original 5-ms physics sample."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
SRC = RUNS / "north-star-half-individual-clock-dev-v1"
BASE = RUNS / "north-star-half-horizon-marker-dev-v1"
sys.path.insert(0, str(RUNS / "north-star-moving-target-deadline-dev-v1"))
from world import geometry, make_view


def read(p):
    return json.loads(p.read_text())


def material_masks(case, design, spec, times):
    with np.load(case / "physics/trajectory.npz") as z:
        t = z["time_s"]
        pos = z["camera_position_m"][0]
        q = z["camera_orientation_wxyz"][0][:, [1, 2, 3, 0]]
    with np.load(case / "physical-target.npz") as z:
        np.testing.assert_array_equal(t, z["time_s"])
        obj = z["measured_xyz"]
    interp = lambda x: np.column_stack([np.interp(times, t, a) for a in x.T])
    rot = Slerp(t, Rotation.from_quat(q))(times).as_matrix()
    view = make_view(design, spec["scene_seed"])
    view.lens[:2] = design["wide_fx_px"]
    output = []
    for p, a, r in zip(interp(pos), interp(obj), rot, strict=True):
        geometry(design, view, a)
        view.paint(p, r)
        pixel = np.where(view.ids == 3)[1]
        output.append((float(np.mean(pixel)) if len(pixel) else None, len(pixel)))
    return output


def ids_at_tick(acts, field):
    seq = [(i, act["tick"]) for act in acts for i in
           (act[field] if field == "released" else [act[field]]) if i is not None]
    assert len(dict(seq)) == len(seq)
    return dict(seq)


def motor(case, acts):
    with np.load(case / "actors.npz") as z:
        raw, joints, request = z["raw_actor"], z["joint_target"], z["body_request"]
        np.testing.assert_allclose(z["time_s"], [v["sim"] for v in acts], atol=1e-8, rtol=0)
    assert raw.shape == joints.shape == (len(acts), 12)
    with np.load(case / "physics/trajectory.npz") as z:
        np.testing.assert_array_equal(z["joint_target_issued_rad"][0, 1:], joints)
        np.testing.assert_array_equal(z["body_command_m_s_rad_s"][0, 1:], request)
    np.testing.assert_allclose(request[:, 2], [v["yaw"] for v in acts], atol=1e-7, rtol=0)
    with np.load(case / "vision/motor-rgb.npz") as z:
        np.testing.assert_array_equal(z["frame_id"], [v["selected"] for v in acts if v["selected"] is not None])
    return raw


def measured_times(f):
    center = (f + .5) / 30
    centers = (np.arange(f, f+10) + .5) / 30
    fine = np.arange(np.ceil((center - 1e-10) * 200), np.floor((center + .3 + 1e-10) * 200) + 1) / 200
    return center, centers, fine


def series(reference, candidate, times, center, design):
    rows = []
    factor = design["original_fx_px"] / design["wide_fx_px"]
    u0 = design["wide_reference_u"]
    for (x, a), (y, b), t in zip(reference, candidate, times, strict=True):
        delta = (abs(y-u0) - abs(x-u0)) * factor if min(a, b) >= 25 else None
        rows.append(dict(ms=float(1000*(t-center)), reference_area=a, dose_area=b, excess_px=delta))
    return rows


def curve(rows):
    spans, start, previous = [], None, None
    for r in rows:
        if r["excess_px"] is not None and r["excess_px"] > 4:
            if start is None:
                start = r["ms"]
            previous = r["ms"]
        elif start is not None:
            spans.append((start, previous))
            start = None
    if start is not None:
        spans.append((start, previous))
    valid = [x["excess_px"] for x in rows if x["excess_px"] is not None]
    return dict(samples=len(rows), common=len(valid), peak=max(valid, default=None),
                first_ms=spans[0][0] if spans else None, last_ms=spans[-1][1] if spans else None,
                longest_sampled_span_ms=max((b-a for a,b in spans), default=0.),
                above_samples=sum(v > 4 for v in valid))


def grade(doses, field):
    measures = {name: dose[field] for name, dose in doses.items()}
    if any(m["samples"] != m["common"] for m in measures.values()):
        return dict(status="unknown", reason="missing_visibility")
    if measures["X"]["peak"] <= 4:
        return dict(status="unknown", reason="removal_within_tolerance")
    safe = None
    bracket = None
    for name in ("clone", "1", "2"):
        dose = doses[name]
        if dose["applied_tick"] is None:
            continue
        if measures[name]["peak"] <= 4:
            if bracket: return dict(status="unknown", reason="nonmonotone")
            if dose["source_ok"] and dose["use_ok"]:
                safe = dose["age_ms"]
        elif safe is not None and dose["source_ok"] and dose["changed_12d"] and not bracket:
            bracket = dict(status="bounded", lower_ms=safe, upper_ms=dose["age_ms"], first_bad_dose=name)
    return bracket or dict(status="unknown", reason="no_delivered_harmful_dose")


def check_images(base, case, f):
    if base == case:
        return
    with np.load(base / "vision/frames.npz") as x, np.load(case / "vision/frames.npz") as y:
        for key in ("raw","enhanced"):
            np.testing.assert_array_equal(x[key][:f+1], y[key][:f+1])


def one_route(design, spec):
    rid = spec["clip_id"]
    stem = rid + "-half"
    ref = SRC / "cases" / (stem + "-clone")
    base_ev = read(ref / "events.json")
    acts = base_ev["acts"]
    base_in = ids_at_tick(acts, "released")
    base_out = ids_at_tick(acts, "selected")
    natural = read(BASE / "cases" / stem / "events.json")
    assert base_in == ids_at_tick(natural["acts"], "released")
    assert base_out == ids_at_tick(natural["acts"], "selected")
    original_motor = motor(ref, acts)
    route = dict(planned=60, used=sum(i < 60 for i in base_out), probes={})
    with np.load(BASE / "cases" / stem / "wall-clock.npz") as z:
        native_t, host_t = z["time_s"], z["host_s"]
    for group, tag in (("uniform","u"),("event","e")):
        f = design["probes"][stem][group]
        k = base_out[f]
        center, centers, fine = measured_times(f)
        if group=="event":
            assert acts[k]["trigger"]
        probe = dict(frame=f, tick=k, trigger=acts[k]["trigger"], doses={})
        probe["baseline_host_age_ms"] = 1000*(natural["acts"][k]["applied_host"] - float(np.interp(center,native_t,host_t)))
        for dose in ("clone","1","2","X"):
            case = ref if dose=="clone" else SRC/"cases"/(stem+"-"+tag+dose)
            ev = read(case/"events.json")
            release = ids_at_tick(ev["acts"], "released")
            selected = ids_at_tick(ev["acts"], "selected")
            for a,b in ((release,base_in),(selected,base_out)):
                assert {i:t for i,t in a.items() if i!=f} == {i:t for i,t in b.items() if i!=f}
            due = None if dose=="X" else k+(0 if dose=="clone" else int(dose))
            assert release.get(f)==due
            raw = motor(case,ev["acts"])
            if case!=ref:
                with np.load(ref/"physics/trajectory.npz") as x, np.load(case/"physics/trajectory.npz") as y:
                    mask=x["time_s"] <= k/50+1e-10
                    for key in ("camera_position_m","camera_orientation_wxyz","imu","joints","contacts_n"):
                        np.testing.assert_array_equal(x[key][0,mask],y[key][0,mask])
                with np.load(ref/"physical-target.npz") as x, np.load(case/"physical-target.npz") as y:
                    np.testing.assert_array_equal(x["measured_xyz"],y["measured_xyz"])
                np.testing.assert_array_equal(original_motor[:k],raw[:k])
            check_images(ref,case,f)
            applied=selected.get(f)
            age=1000*(applied/50-center) if applied is not None else None
            grid=np.r_[centers, fine, [applied/50] if applied is not None else []]
            masks=material_masks(case,design,spec,grid)
            coarse,dense=masks[:10],masks[10:10+len(fine)]
            if dose=="clone":
                refcoarse,reffine=coarse,dense
            native_score=read(SRC/"scores"/(case.name+".json"))
            for j,(x,a) in enumerate(coarse):
                old=native_score["frames"][f+j]
                assert old["truth_area"]==a
                assert x==old["truth_x"]
            seen=ev["acts"][applied]["marker"] if applied is not None else None
            use=ev["acts"][applied]["control_uv"] if applied is not None else None
            source_ok=bool(seen and coarse[0][1]>=25 and abs(seen[0]-coarse[0][0])<=16)
            use_ok=bool(use and masks[-1][1]>=25 and abs(use[0]-masks[-1][0])<=16)
            s0=series(refcoarse,coarse,centers,center,design)
            s1=series(reffine,dense,fine,center,design)
            changed=np.flatnonzero(np.any(original_motor!=raw,axis=1))
            result=dict(due_tick=due,applied_tick=applied,age_ms=age,source_ok=source_ok,use_ok=use_ok,
                        other_releases=len(base_in)-1,other_used=len(base_out)-1,
                        changed_12d=len(changed),first_12d_tick=int(changed[0]) if len(changed) else None,
                        centers=s0,physics=s1)
            for horizon in (100,200,300):
                for label,values in (("C",s0),("P",s1)):
                    result[label+str(horizon)]=curve([r for r in values if r["ms"]<=horizon+1e-7])
            probe["doses"][dose]=result
        probe["deadlines"]={key:grade(probe["doses"],key) for key in ("C100","C200","C300","P100","P200","P300")}
        route["probes"][group]=probe
    return route


def main(out):
    d=read(SRC/"design.json")
    routes={s["clip_id"]:one_route(d,s) for s in d["clips"]}
    counts={}
    for group in ("uniform","event"):
        n=sum(r["probes"][group]["deadlines"]["C300"]["status"]=="bounded" for r in routes.values())
        ci=binomtest(n,len(routes)).proportion_ci()
        counts[group]=dict(assigned=len(routes),bounded=n,unknown=len(routes)-n,exact95=[ci.low,ci.high])
    pairs=[(r["probes"]["event"]["deadlines"]["C300"]["status"],r["probes"]["uniform"]["deadlines"]["C300"]["status"]) for r in routes.values()]
    discord=[a=="bounded" for a,b in pairs if a!=b]
    n=sum(v["planned"] for v in routes.values())
    bound=sum(len({p["frame"] for p in v["probes"].values() if p["deadlines"]["C300"]["status"]=="bounded"}) for v in routes.values())
    summary=dict(routes=routes,cohorts=counts,paired_discordance_exact_p=binomtest(sum(discord),len(discord)).pvalue if discord else 1.,
                 stream=dict(assigned=n,used=sum(r["used"] for r in routes.values()),timely=bound,late=0,unknown=n-bound))
    out.write_text(json.dumps(summary,sort_keys=True,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

