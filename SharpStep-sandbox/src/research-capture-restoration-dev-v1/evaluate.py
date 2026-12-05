"""Factorial exposure and restoration study on the six CPU Go2 development pairs."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / "research-scope-v1"))
import fork_quality as fq

POLICY_PATH = RUNS / "research-shutter-policy-dev-v1/evaluate.py"
spec = importlib.util.spec_from_file_location("exposure_policy", POLICY_PATH)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
SEEDS = tuple(range(218301, 218307))
ACQUISITION = RUNS / "research-isaac5-cpu-v1"
SHUTTER = np.array([2, 8, 16])
READOUT = .012
LIGHT = 10000
POST = {"sensors": "kinematic_sensor_residual", "sensors_body": "kinematic_residual"}
PRE = ("fixed", "sensors", "sensors_body")
INDICES = np.arange(2, 14)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@dataclass(frozen=True)
class Observer:
    rate_hz: int
    delay_ms: int
    model_file: str


OBSERVERS = {"nominal": Observer(200, 5, "200Hz-wait0.npz"),
             "slow-post": Observer(10, 20, "10Hz_20ms-wait0.npz")}


def training():
    labels = fq.read(RUNS / "research-scope-v1/pre_capture_dev.json")
    assert labels["shutters_ms"] == SHUTTER.tolist()
    rows = [r for r in labels["frames_by_trajectory"] if r["split"] == "train"]
    clips = [c for c in fq.read(RUNS.parent / labels["source_manifest"])["clips"]
             if c["split"] == "train" and c["scene"] == "covered"]
    assert {r["seed"] for r in rows} == {7401, 7411, 7421}
    (sensor, body, _), diff = policy.get_features(clips, rows)
    costs = np.array([r["expected_mse"][str(LIGHT)] for r in rows])
    models = {mode: policy.ridge(policy.features(sensor, body, mode), costs - costs[:, 1, None])
              for mode in ("sensors", "both")}
    return int(SHUTTER[costs.mean(axis=0).argmin()]), models, len(rows)


def schedule(row, models, fixed):
    decision = row["center"] - .020
    t = row["time"]
    imu = policy.SensorStream(row["imu"], t, t, t + .005)
    streams = (imu, row["stance_stream"], row["body_command_stream"])
    sensor, body = policy.input_blocks(*streams, decision, row["lever"])
    maxdiff = 0.
    for i, q in enumerate(decision):
        limited = [policy.prefix(stream, q) for stream in streams]
        assert all(stream.delivered_s[-1] <= q + 1e-10 for stream in limited)
        sp, bp = policy.input_blocks(*limited, [q], row["lever"])
        maxdiff = max(maxdiff, np.abs(sp[0] - sensor[i]).max(), np.abs(bp[0] - body[i]).max())
    assert maxdiff < 1e-12
    actions = {"fixed": np.full(len(decision), fixed)}
    for mode, label in (("sensors", "sensors"), ("both", "sensors_body")):
        actions[label] = SHUTTER[policy.predict(policy.features(sensor, body, mode), models[mode]).argmin(axis=1)]
    assert np.all(decision < row["center"] - (READOUT + SHUTTER.max()/1000)/2)
    return actions, float(maxdiff)


def captures(track, scene, times, actions, seed):
    rays = fq.pixels(fq.WIDTH, fq.HEIGHT, "cpu")
    scan = READOUT * (np.linspace(0, 1, fq.HEIGHT) - .5)
    samples = (np.arange(7) + .5) / 7 - .5
    sharp, depths, captures = [], [], []
    def render(t):
        pos, rot = track(t)
        return scene.render(fq.tensor(pos, "cpu"), fq.tensor(rot, "cpu"), rays)
    for j, center in enumerate(times):
        ref, depth, _ = render(np.full((1, 1, 1), center))
        sharp.append(ref[0, 0].mul(255).round().byte().numpy())
        depths.append(depth[0, 0].numpy())
        alternatives = {}
        for ms in sorted({int(a[j]) for a in actions.values()}):
            instants = center + scan[None, None, :] + (ms/1000) * samples[None, :, None]
            rgb, _, _ = render(instants)
            signal = rgb.mean(dim=1)[0].clamp(0, 1).numpy()
            # Matched captures share exact pixels for all policies. Branches share their RNG keys.
            count = LIGHT * ms / 8
            shot = np.random.default_rng([91277, seed, j, ms])
            read = np.random.default_rng([3412, seed, j])
            noisy = (shot.poisson(count * signal) + read.normal(0, 3., signal.shape)) / count
            alternatives[ms] = np.rint(255 * np.clip(noisy, 0, 1)).astype(np.uint8)
        captures.append(alternatives)
    raw = {k: np.stack([captures[j][ms] for j, ms in enumerate(a)]) for k, a in actions.items()}
    return np.stack(sharp), np.stack(depths), raw


def pose_models(observer):
    with np.load(fq.LIB / observer.model_file) as w:
        return {mode: [w[f"{mode}_{k}"] for k in ("mean", "scale", "intercept", "weights")]
                for mode in POST.values()}


def post_pose(row, stream, mode, weights, ready):
    current = row | {"ready": ready}
    inputs = fq.control_inputs(current, stream, fq.SPAN, 0, only_mode=mode)
    poses = fq.predict_control(mode, inputs, weights).astype(np.float32)
    # Verify full post features/predictions against one decision at a time on truncated streams.
    diff = 0.
    for j, cutoff in enumerate(ready):
        cut = {k: policy.prefix(row[k], cutoff) for k in ("body_command_stream", "stance_stream")}
        view = current | cut | {"ready": np.array([cutoff])}
        past = fq.control_inputs(view, policy.prefix(stream, cutoff), fq.SPAN, 0, only_mode=mode)
        check = fq.predict_control(mode, past, weights).astype(np.float32)
        diff = max(diff, float(np.abs(check[0] - poses[j]).max()))
    assert diff < 1e-6
    return poses, diff


def scores(raw, ref, depth, track, row, selected, models, nets, fields, cache, observer):
    inds = INDICES
    ready = row["center"] + (READOUT + selected/1000) / 2
    stream = fq.SensorCondition(observer.rate_hz, observer.delay_ms).stream(row["time"], row["imu"], np.load(fq.LIB / "imu_scale.npy"),
                                                  np.random.default_rng(0))
    truth, _, _ = fq.reference_tracks(fq.grayscale(ref[inds])[0], depth[inds], *track(row["center"][inds]), max_depth=1)
    images = {"sharp": fq.grayscale(ref[inds])}
    variants = {"raw": raw[inds]}
    post_diff = 0.
    for label, mode in POST.items():
        key = label, tuple(selected)
        if key not in cache:
            pose, diff = post_pose(row, stream, mode, models[mode], ready)
            restored = np.empty_like(raw[inds])
            for ms in np.unique(selected[inds]):
                slots = np.flatnonzero(selected[inds] == ms)
                for start in range(0, len(slots), 3):
                    out = slots[start:start+3]
                    restored[out] = fq.restore(raw, inds[out], pose, fields[ms], fq.CHECKPOINT, nets, "cpu")
            cache[key] = (restored, diff)
        variants[label], diff = cache[key]
        post_diff = max(diff, post_diff)
    out = {}
    for name, image in variants.items():
        images[name] = fq.grayscale(image)
        cropped = (image[:, 8:-8, 8:-8].astype(np.float32) - ref[inds, 8:-8, 8:-8])/255
        frame_psnr = -10*np.log10(np.maximum(np.mean(cropped**2, axis=(1,2,3)), 1e-12))
        out[name] = {"mean_psnr_db": float(np.mean(frame_psnr)), "frames_psnr_db": frame_psnr.tolist(),
                     "endpoint_sum_px192": 0., "retained": 0}
    count = 0
    if len(truth[0]):
        alive, eligible, errors = fq.score_track_endpoints(images, truth, fq.WIDTH/192, 2.0)
        count = int(eligible.sum())
        for name, entry in out.items():
            entry.update(endpoint_sum_px192=float(sum(errors[name])), retained=int(alive[name][-1,eligible].sum()))
    return count, out, post_diff


def pair(design, net, fields, motion_models, fixed, capture_models, observer, directory):
    seed, surface, fork = design["seed"], design["surface"], design["onset_s"]
    assert seed in SEEDS
    path = ACQUISITION / "recordings" / f"exposure-restoration-state-{surface}-{seed}" / "data"
    meta = fq.read(path / "metadata.json")
    centers = np.ceil((fork-1e-8)*30)/30 + np.arange(-2, 12)/30
    output = {"seed": seed, "surface": surface, "maneuver":design["maneuver"], "fork_s": fork,
              "centers_s": centers.tolist(), "branches":[]}
    with np.load(path / "trajectories.npz") as data:
        t = data["time_s"]
        positions = data["camera_position_m"]
        assert np.array_equal(positions[0,t<fork], positions[1,t<fork])
        prefix = positions[0,t<fork]
        scene = fq.TargetScene(prefix, [seed,7123], "covered", "cpu")
        scene.room[1,0] = float(prefix[-1,0]+.88)
        for k in range(2):
            available = positions[k, (t >= centers[0]-.02) & (t <= centers[-1]+.02)]
            bounds=scene.room.numpy()
            assert np.all((available > bounds[0]) & (available < bounds[1]))
            track = fq.CameraTrack(t, positions[k], data["camera_orientation_wxyz"][k])
            row = {"time": t, "center":centers, "imu":data["imu"][k], "lever":np.asarray(meta["camera_offset_m"]),
                   "force":data["contacts_n"][k], "foot_position":data["foot_position_b_m"][k], **fq.command_streams(data,k)}
            row = fq.with_stance_stream(row, {"rate_hz":100,"delay_ms":5})
            actions, pre_diff = schedule(row, capture_models, fixed)
            sharp, depth, raw = captures(track, scene, centers, actions, seed)
            cached, by_pre, counts = {}, {}, []
            branch = {"index":k, "pre_prefix_diff":pre_diff, "by_pre":by_pre}
            for strategy in PRE:
                use = actions[strategy]
                n, metrics, diff = scores(raw[strategy], sharp, depth, track, row, use, motion_models, net, fields, cached, observer)
                counts.append(n)
                by_pre[strategy]={"shutters_ms":use.tolist(), "post_prefix_diff":diff, "metrics":metrics}
            assert len(set(counts)) == 1
            branch["eligible"] = counts[0]
            output["branches"].append(branch)
    write(directory/f"pair-{seed}.json", output)
    return output


def aggregate(rows):
    result = {}
    for pre in PRE:
        for post in ("raw", *POST.keys()):
            scores = [x["by_pre"][pre]["metrics"][post] for x in rows]
            n = sum(x["eligible"] for x in rows)
            result[f"{pre}/{post}"] = {"psnr_db":float(np.mean([s["mean_psnr_db"] for s in scores])),
                                      "capped_px192":sum(s["endpoint_sum_px192"] for s in scores)/n if n else None,
                                      "retained_pct":100*sum(s["retained"] for s in scores)/n if n else None}
    return result


def summarize(pairs, fixed, train_frames):
    rows = [b for p in pairs for b in p["branches"]]
    byseed = {p["seed"]:aggregate(p["branches"]) for p in pairs}
    metrics = {"psnr_db","capped_px192","retained_pct"}
    definitions = {"pre_at_no_post_command":("sensors_body/sensors","sensors/sensors"),
                   "pre_at_post_command":("sensors_body/sensors_body","sensors/sensors_body"),
                   "post_at_no_pre_command":("sensors/sensors_body","sensors/sensors"),
                   "post_at_pre_command":("sensors_body/sensors_body","sensors_body/sensors"),
                   "full_minus_fixed_with_post":("sensors_body/sensors_body","fixed/sensors_body"),
                   "full_minus_fixed_no_post_command":("sensors_body/sensors_body","fixed/sensors")}
    aggregate_values = aggregate(rows)
    def differences(stats):
        d = {k:{m: stats[a][m]-stats[b][m] for m in metrics} for k,(a,b) in definitions.items()}
        d["command_interaction"] = {m:d["pre_at_post_command"][m]-d["pre_at_no_post_command"][m] for m in metrics}
        return d
    distinct = sum(np.count_nonzero(np.array(r["by_pre"]["sensors"]["shutters_ms"])[INDICES] !=
                                    np.array(r["by_pre"]["sensors_body"]["shutters_ms"])[INDICES]) for r in rows)
    return {"seed_list": list(SEEDS), "scored_frames":len(rows)*len(INDICES), "train_frames_shutter":train_frames,
            "independent_paired_seeds":len(pairs), "fixed_shutter_ms":fixed, "eligible_tracks":sum(r["eligible"] for r in rows),
            "counts_scored_shutters_ms":{p:dict(Counter(ms for r in rows for ms in r["by_pre"][p]["shutters_ms"][2:])) for p in PRE},
            "decisions_changed_by_pre_body_scored":int(distinct), "metrics":aggregate_values, "contrasts":differences(aggregate_values),
            "by_seed":byseed,"by_seed_contrasts":{k:differences(s) for k,s in byseed.items()},
            "pre_truncated_stream_max_absolute_difference":max(r["pre_prefix_diff"] for r in rows),
            "post_truncated_stream_max_absolute_difference":max(r["by_pre"][p]["post_prefix_diff"] for r in rows for p in PRE)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post-stream", choices=OBSERVERS, default="nominal")
    args = parser.parse_args()
    observer = OBSERVERS[args.post_stream]
    directory = OUT if args.post_stream == "nominal" else OUT / args.post_stream
    directory.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    fixed, fits, train_frames = training()
    weight, _ = fq.load_models([fq.CHECKPOINT], fq.TRAIN/"models", "cpu")
    fields = {ms:fq.MotionFields(fq.HEIGHT, fq.WIDTH, ms/1000, READOUT, trajectory_span_s=.030) for ms in SHUTTER}
    motion = pose_models(observer)
    designs = fq.read(ACQUISITION/"design.json")["pairs"]
    assert tuple(p["seed"] for p in designs) == SEEDS
    pairs = []
    with torch.inference_mode():
        for d in designs:
            result = pair(d, weight[fq.CHECKPOINT], fields, motion, fixed, fits, observer, directory)
            pairs.append(result)
            print("completed", d["seed"], [b["eligible"] for b in result["branches"]], flush=True)
    summary = summarize(pairs, fixed, train_frames)
    summary["post_observer"] = vars(observer)
    write(directory/"summary.json", summary)
    inputs = [Path(__file__), POLICY_PATH, RUNS/"research-scope-v1/fork_quality.py", ACQUISITION/"design.json",
              RUNS/"research-scope-v1/pre_capture_dev.json", fq.LIB/observer.model_file,
              fq.LIB/"imu_scale.npy", fq.TRAIN/"models"/f"{fq.CHECKPOINT}.pt"]
    inputs.extend(ACQUISITION/"recordings"/f"exposure-restoration-state-{d['surface']}-{d['seed']}"/"data"/"trajectories.npz" for d in designs)
    write(directory/"input-sha256.json", {str(p.resolve().relative_to(RUNS.parent)):sha256(p.read_bytes()).hexdigest() for p in inputs})


if __name__ == "__main__":
    main()
