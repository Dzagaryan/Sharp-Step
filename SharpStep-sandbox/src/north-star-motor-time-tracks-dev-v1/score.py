"""Score static coordinates at the actual 12-D actuator application assigned to each RGB."""
import argparse
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from fuse_motion import correction
from motion_at_motor import HERE, LAGS, features, infer, poses, read, sha, streams

RUNS = HERE.parent
STAND = RUNS.parent
sys.path[:0] = [str(STAND), str(STAND/"control_gs"), str(STAND/"restoration"),
                str(RUNS/"north-star-collider-scene-dev-v1"), str(RUNS/"north-star-wall-clock-v1")]
import scene_v2
import gather_launcher
from render import Renderer, to_uint8, FX, CX, CY
from evaluate_feature_tracks import follow_tracks, reference_tracks

SRC = RUNS / "north-star-preview-confirm-v1"
PHOTON = RUNS / "north-star-single-shutter-transfer-dev-v1" / "scores"
IDS = np.arange(36, 48)
MID = np.array([CX, CY])
cv2.setNumThreads(1)


def rays(uv, depth):
    return np.column_stack((np.ones(len(uv)), (MID - uv) / FX)) * np.broadcast_to(depth, (len(uv),))[:, None]


def pixel(points):
    return MID - FX * points[:, 1:] / points[:, :1]


def transport(uv, depth, delta):
    q = rays(uv, depth)
    return pixel((q - delta[:3]) @ Rotation.from_rotvec(delta[3:]).as_matrix())


def trace(gray, known):
    # This is the native forward/backward LK. Save coordinates as well as the existing error metric.
    uv = known[0].copy()
    positions = [uv.copy()]
    lives = [np.ones(len(uv), bool)]
    settings = {"winSize": (15, 15), "maxLevel": 2,
                "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .002)}
    for a,b in zip(gray[:-1], gray[1:]):
        forward, ok1, _ = cv2.calcOpticalFlowPyrLK(a, b, uv[:, None], None, **settings)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, forward, None, **settings)
        lives.append(lives[-1] & ok1[:, 0].astype(bool) & ok2[:, 0].astype(bool) &
                     (np.linalg.norm(back[:, 0] - uv, axis=1) <= 2.))
        uv = forward[:, 0]
        positions.append(uv.copy())
    return np.stack(positions), np.stack(lives)


def verify_sources(case, z, ch, ticks, host_times):
    ledger = read(case/"sensor-packet-ledger.json")["rows"]
    confirmed = {}
    t = z["time_s"]
    for r in ledger:
        i = round(r["measured_sim_s"] * 200)
        kind = r["kind"]
        if kind == "imu":
            vector = z["imu"][0,i]
            delay = .020
        elif kind == "joint_encoders":
            vector = np.r_[z["joints"][0,i], z["contacts_n"][0,i]]
            delay = .020
        elif kind == "stance":
            vector = np.r_[z["foot_position_b_m"][0,i].ravel(), z["contacts_n"][0,i]]
            delay = .005
        else:
            raise ValueError(kind)
        assert abs(r["measured_sim_s"] - t[i]) < 1e-8 and abs(r["available_sim_s"] - t[i] - delay) < 1e-8
        assert r["values_sha256"] == sha(vector.astype("f4"))
        confirmed[kind, i] = r
    checks = 0
    for name, kind in (("imu", "imu"), ("joints", "joint_encoders"), ("contact", "stance")):
        measured, available, _ = ch[name]
        indices = np.searchsorted(available, ticks[:, None] - LAGS - 1e-8) - 1
        for fr, choices in enumerate(indices):
            for i in choices:
                r = confirmed[kind, round(measured[i] * 200)]
                assert r["host_observed_s"] < host_times[fr] and r["available_sim_s"] < ticks[fr]
                checks += 1
    for key in ("body", "targets"):
        measured, available, values = ch[key]
        np.testing.assert_allclose(available, measured, rtol=0, atol=1e-9)
        slots = np.unique(np.searchsorted(available, ticks[:,None] - LAGS - 1e-8) - 1)
        native_ix = np.rint((measured[slots] + .005) * 200).astype(int)
        if key == "targets":
            np.testing.assert_allclose(values[slots], z["joint_target_rad"][0,native_ix], atol=2e-7, rtol=0)
        else:
            np.testing.assert_allclose(values[slots], z["command"][0,native_ix], atol=2e-7, rtol=0)
    return checks


def score(case, seed, weights, fusion_weights=None):
    vis = case / "vision"
    controller = read(vis/"controller.json")
    clock = read(vis/"wall-clock.json")
    receipts = {a["frame_id"]: a for a in controller["applied"]}
    stages = read(vis/"photon-stages.json")["frames"]
    delivery = read(vis/"async-delivery.json")
    anchors = read(PHOTON / (case.name + ".json"))
    with np.load(vis/"photon-rgb.npz") as image_data:
        rgb = image_data["enhanced_rgb"][IDS]
    with np.load(vis/"frames.npz") as fr:
        origins, rot = fr["origin"][IDS], fr["rotation"][IDS]
    with np.load(vis/"all-actor-applications.npz") as act:
        at, output = act["applied_sim_s"], act["raw_actor_12"]
    centers = (IDS + .5) / 30
    ticks = np.array([receipts[i]["t"] for i in IDS])
    host = np.array([clock["epoch_monotonic_s"] + clock["frames"][i]["host_used_s"] for i in IDS])
    for k, i in enumerate(IDS):
        pos = np.argmin(abs(at - ticks[k]))
        tag = sha(rgb[k])
        assert tag == stages[i]["enhanced_rgb_sha256"] == delivery[i]["rgb_sha256"]
        assert tag == anchors["frames"][k]["ms"]["8"]["post_sha"]
        assert abs(at[pos] - ticks[k]) < 1e-8 and sha(output[pos]) == receipts[i]["action_sha256"]
        assert controller["rows"][i]["used_s"] == ticks[k] and delivery[i]["wall_completed"] < host[k]
        assert i == clock["frames"][i]["frame_id"] == delivery[i]["frame_id"]
    assert np.all(np.diff(ticks) > 0) and np.all(ticks > centers) and np.all(np.diff(host) > 0)
    with np.load(case/"physics/trajectory.npz") as z:
        # Load the arrays once, instead of decompressing the trajectory per telemetry row.
        native = {key: z[key] for key in z.files}
    ch = streams(native)
    confirmed = verify_sources(case, native, ch, ticks, host)
    x = features(ch, centers, ticks)
    predictions = infer(weights, x, ticks - centers)
    for k,tick in enumerate(ticks):
        cut = {name: tuple(a[available < tick - 1e-8] for a in (mt,available,values))
               for name, (mt,available,values) in ch.items()}
        check = features(cut, centers[k:k+1], ticks[k:k+1])
        for mode in x:
            np.testing.assert_array_equal(check[mode][0], x[mode][k])
    applied_p, applied_r = poses(native,ticks)
    reference_rotation = Rotation.from_matrix(rot)
    center_p, center_r = poses(native,centers)
    np.testing.assert_allclose(center_p,origins,rtol=0,atol=2e-6)
    np.testing.assert_allclose(center_r.as_matrix(),rot,rtol=0,atol=2e-6)
    truth_delta = np.column_stack((reference_rotation.inv().apply(applied_p - origins),
                                   (reference_rotation.inv()*applied_r).as_rotvec()))
    view = Renderer.from_pose(origins[0], rot[0], seed, True)
    view.call = gather_launcher.load()
    sharp, depths, applied_depth = [], [], []
    for k in range(len(IDS)):
        view.paint(origins[k],rot[k])
        depths.append(view.depth.copy())
        color = to_uint8(view.linear)
        assert sha(color) == anchors["frames"][k]["ms"]["8"]["sharp_sha"]
        sharp.append(cv2.cvtColor(color, cv2.COLOR_RGB2GRAY))
        view.paint(applied_p[k], applied_r[k].as_matrix())
        applied_depth.append(view.depth.copy())
    known, _, depth0 = reference_tracks(sharp[0], np.stack(depths), origins, rot, max_depth=1.)
    eligible = follow_tracks(sharp, known, 2.)[0][-1]
    assert eligible.sum() == anchors["eligible"]
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgb]
    tracked, valid = trace(gray, known)
    old_errors = follow_tracks(gray, known, 2.)[1]
    for k in range(1, len(IDS)):
        np.testing.assert_array_equal(valid[k],np.isfinite(old_errors[k-1]))
        np.testing.assert_allclose(np.linalg.norm(tracked[k] - known[k],axis=1)[valid[k]],
                                   old_errors[k-1,valid[k]],rtol=0,atol=1e-6)
    endpoint = np.clip(np.nan_to_num(old_errors[-1, eligible] / 2., nan=2.),0,2)
    np.testing.assert_allclose(endpoint.mean(dtype=np.float64), anchors["methods"]["F8"]["track"]["common"]["epe"], rtol=0, atol=1e-9)
    extra = {}
    if fusion_weights is not None:
        past = centers - 1/30
        prior = infer(weights,features(ch,past,centers),centers-past)
        for mode, coefficient in fusion_weights.items():
            d = correction(tracked, prior[mode], predictions[mode], ticks-centers) * coefficient
            d[0] = 0.
            extra["visual_" + mode] = d
    world = origins[0] + rays(known[0],depth0) @ rot[0].T
    rows = []
    for k,i in enumerate(IDS):
        center_points = (world - origins[k]) @ rot[k]
        actor_points = (world - applied_p[k]) @ applied_r[k].as_matrix()
        target = pixel(actor_points)
        np.testing.assert_allclose(pixel(center_points),known[k],rtol=0,atol=7e-5)
        ix, iy = np.rint(target).astype(int).T
        z = actor_points[:,0]
        inside = (ix>=8)&(ix<376)&(iy>=8)&(iy<208)&(z>.1)
        inside &= abs(applied_depth[k][iy.clip(0,215),ix.clip(0,383)]-z) <= .035+.03*z
        selected = inside & eligible
        uv = tracked[k]
        older = tracked[k-1] if k else uv
        projected = {"hold":uv, "visual_velocity":uv + (uv-older)*30*(ticks[k]-centers[k])}
        projected.update({name:projected["visual_velocity"] + d[k] for name,d in extra.items()})
        projected.update({name:transport(uv,.75,delta[k]) for name,delta in predictions.items()})
        projected["truth_pose_fixed_depth"] = transport(uv,.75,truth_delta[k])
        projected["truth_pose_depth"] = transport(uv,center_points[:,0],truth_delta[k])
        np.testing.assert_allclose(transport(known[k],center_points[:,0],truth_delta[k]),target,rtol=0,atol=1e-4)
        metrics = {}
        for name, pred in projected.items():
            err = np.linalg.norm(pred-target,axis=1)/2.
            scored = np.where(valid[k], np.minimum(2.,err), 2.)
            if selected.sum() == 0:
                raise ValueError((case.name,i,"no qualified motor-time points"))
            alive = selected & valid[k]
            metrics[name] = {"epe":float(scored[selected].mean()),"uncapped_valid_epe":float(err[alive].mean()) if alive.any() else None,
                             "within_075":int((alive & (err<=.75)).sum())}
        rows.append({"frame":int(i),"center_s":centers[k],"motor_s":ticks[k],
                     "host_age_ms":clock["frames"][i]["scheduled_center_to_use_ms"],
                     "scheduled_within_period":bool(clock["frames"][i]["scheduled_center_to_use_ms"]<=1000/30),
                     "eligible":int(eligible.sum()),"visible_at_motor":int(selected.sum()),"valid_flow":int((selected&valid[k]).sum()),
                     "metrics":metrics})
    return {"case":case.name, "verified_sensor_lag_uses":confirmed,"centertime_epe":anchors["methods"]["F8"]["track"]["common"]["epe"],
            "rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--clip",default=None)
    p.add_argument("--fusion",type=Path)
    a=p.parse_args()
    fusion_weights=read(a.fusion)["weights"] if a.fusion else None
    a.out.mkdir(parents=True,exist_ok=True)
    scene_v2.install_renderer()
    with np.load(a.weights) as weights:
        for route in read(SRC/"design.json")["clips"]:
            if a.clip and a.clip!=route["clip_id"]:
                continue
            for branch in ("positive","negative","hold"):
                case=SRC/"cases"/(route["clip_id"]+"-"+branch)
                result=score(case,route["scene_seed"],weights,fusion_weights)
                (a.out/(case.name+".json")).write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
