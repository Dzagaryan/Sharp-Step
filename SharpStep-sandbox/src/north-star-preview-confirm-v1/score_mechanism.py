"""Prospective test of the single frozen projection forecast on new equal-GS8 triplets."""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "north-star-preview-mechanism-v1"
sys.path.insert(0, str(FROZEN))
from new_audit import BRANCHES, C, LOCK, OFFSETS, ServoMotion, correction, gold, np, projected_pixels, take

HERO = 36
MARGIN = .050
ONE_SIDE_MISS = sum(comb(12, j) for j in range(3))/2**12


def read(path):
    return json.loads(path.read_text())


def prediction(packet_data, weights):
    center, lock = C[HERO], LOCK[HERO]
    head = ServoMotion()
    for j in np.flatnonzero(packet_data["time_s"] <= lock+1e-10):
        t = packet_data["time_s"][j]
        imu, joints = packet_data["imu"][j], packet_data["joints"][j]
        head.telemetry(t, imu[:3], imu[3:], joints[:12], joints[12:], packet_data["contacts_n"][j])
    raw_sensor = head.predict(center, lock, mode="S_joint").copy()
    yaw_times = packet_data["body_command_available_s"]
    prior = (yaw_times >= -1e-9) & (yaw_times < lock-1e-10)
    yaw = packet_data["body_command_m_s_rad_s"][prior,2]
    assert len(yaw) and np.all(yaw==0.) and head.last_valid
    packet = packet_data["packet"]
    assert packet["arrived_s"] < lock < packet["starts_s"] < center
    return dict(sensor=raw_sensor, dropped=raw_sensor+correction(center,lock,yaw_times[prior],yaw,weights,None),
                preview=raw_sensor+correction(center,lock,yaw_times[prior],yaw,weights,packet))


def projected(path):
    return projected_pixels(path[None], 1.)[0]


def triplet(folder, route, weights, require_gs8):
    errors = {mode:[] for mode in ("sensor","dropped","preview")}
    true_rays, predicted_common, signatures = [], [], []
    for b in BRANCHES:
        case = folder/"cases"/f"{route}-{b}"
        d = take(case)
        plan = read(case/"vision/photon-stages.json")["plans"][str(HERO)]
        if require_gs8:
            assert plan["exposure_ms"]==8
        assert abs(plan["center_s"]-C[HERO])<1e-9 and abs(plan["lock_s"]-LOCK[HERO])<1e-9
        signatures.append(d["witness"]["strict_sensor_signature"])
        truth = projected(gold(d,8)[HERO])
        preds = prediction(d,weights)
        true_rays.append(truth)
        predicted_common.append(np.stack([preds["sensor"],preds["dropped"]]))
        for m, pose in preds.items():
            times = np.linspace(-.004,.004,5)
            clipped = np.stack([np.interp(times,OFFSETS,col) for col in pose.T],axis=1)
            residual = projected(clipped)-truth
            errors[m].append(float(np.mean(np.sum(residual**2,axis=-1))))
    assert len(set(signatures))==1
    for twin in predicted_common[1:]:
        np.testing.assert_array_equal(predicted_common[0],twin)
    truth = np.array(true_rays)
    rmse = {k:float(np.sqrt(np.mean(v))) for k,v in errors.items()}
    return dict(clip_id=route, rmse_px192=rmse, gain_vs_sensor=rmse["sensor"]-rmse["preview"],
                gain_vs_dropped=rmse["dropped"]-rmse["preview"],
                identical_comparator_prefix=True,
                three_branch_ambiguity=float(np.sqrt(np.mean(np.sum((truth-truth.mean(axis=0))**2,axis=-1)))),
                branch_order=BRANCHES, branch_mse=errors)


def old_check(weights):
    for r in ("fork-01","fork-02","fork-03"):
        v = triplet(HERE.parent/"north-star-preview-forks-v1",r,weights,False)
        reference = read(FROZEN/f"new-{r}.json")["geometry"]["gs8_1.0m"][HERO]
        np.testing.assert_allclose([v["rmse_px192"]["sensor"],v["rmse_px192"]["preview"],v["three_branch_ambiguity"]],
            [reference["mean_three_branch_ray_rmse"]["S"],reference["mean_three_branch_ray_rmse"]["preview60"],
             reference["three_branch_oracle_rms"]],rtol=0,atol=1e-10)
        assert abs(v["rmse_px192"]["dropped"]-v["rmse_px192"]["sensor"]) < 1e-10


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-check",action="store_true")
    args=parser.parse_args()
    weights_path=FROZEN/"head-preview60.npz"
    with np.load(weights_path) as z: weights={k:z[k] for k in z}
    old_check(weights)
    if args.self_check:
        print("three source triplets reproduce the frozen pilot")
        return
    audit=read(HERE/"audit.json")
    design=read(HERE/"design.json")
    ids=[s["clip_id"] for s in design["clips"]]
    assert ids==[f"confirm-{i:02d}" for i in range(1,13)]
    assert audit["registered_triplets"]==12
    outcome=dict(assigned_triplets=12, unit="one independent initialization, all three branch errors pooled before square root",
                 frame_id=HERO,center_s=C[HERO],lock_s=LOCK[HERO], true_depth_m=1.,
                 exposure_ms=8., practical_gain_px192=MARGIN, weight_sha256=hashlib.sha256(weights_path.read_bytes()).hexdigest(),
                 family_coverage_lower_bound=1-2*ONE_SIDE_MISS,
                 unverified=[], rows=[], tests={}, claim_confirmed=False)
    for route in ids:
        if not audit["triplets"].get(route,{}).get("valid"):
            outcome["unverified"].append(route)
        else:
            outcome["rows"].append(triplet(HERE,route,weights,True))
    if audit["valid_triplets"] == 12 and audit["all_technical_and_geometric_valid"] and not outcome["unverified"]:
        for endpoint in ("gain_vs_sensor","gain_vs_dropped"):
            values=np.array([r[endpoint] for r in outcome["rows"]])
            lower=float(np.sort(values)[2])
            outcome["tests"][endpoint]=dict(mean=float(values.mean()),median=float(np.median(values)),lower=lower,
                minimum=float(values.min()),maximum=float(values.max()),above_margin=int(sum(values>MARGIN)),pass_margin=lower>MARGIN)
        outcome["claim_confirmed"]=all(t["pass_margin"] for t in outcome["tests"].values())
    (HERE/"mechanism-result.json").write_text(json.dumps(outcome,indent=2,allow_nan=False)+"\n")
    print(json.dumps(outcome["tests"]))

if __name__=="__main__":
    main()
