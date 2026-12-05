"""Freeze short-horizon angular predictors and compare their transfer by physical mission."""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "cache/grandtour-cadence/python"))
sys.path.insert(0, str(ROOT))
from grandtour_read import zarr_array

CACHE = ROOT / "cache/grandtour-exposure"
CHANNELS = {"hdr_front": [], "stim320_imu": ["ang_vel"], "anymal_command_twist": ["angular", "linear"]}
MODES = ("sensor", "current", "stale", "sign")
PENALTIES = (.001, .01, .1)


def load_channels(folder):
    groups = {}
    for group, fields in CHANNELS.items():
        with tarfile.open(folder / (group + ".tar")) as archive:
            series = {field: zarr_array(archive, f"{group}/{field}") for field in ["timestamp", *fields]}
        time = series["timestamp"]
        if not np.all(np.diff(time) > 0) or any(
                len(v) != len(time) or not np.isfinite(v).all() for v in series.values()):
            raise ValueError(f"Unexpected channel in {folder.name}: {group}")
        groups[group] = series
    return groups


def hold(times, values, query, age_limit):
    index = np.searchsorted(times, query, side="right") - 1
    bounded = np.maximum(index, 0)
    return values[bounded], (index >= 0) & (query - times[bounded] <= age_limit)


def examples(folder):
    data = load_channels(folder)
    frame = data["hdr_front"]["timestamp"]
    t0 = frame[0]
    frame = frame - t0
    gyro = data["stim320_imu"]
    command = data["anymal_command_twist"]
    gt = gyro["timestamp"] - t0
    ct = command["timestamp"] - t0
    velocity = np.c_[command["angular"][:, 2], command["linear"][:, :2]]
    shutter = frame - .0055
    cutoff = shutter - .025
    history = cutoff[:, None] + np.array([-.100, -.040, -.015, 0.])
    motion, ok_gyro = hold(gt, gyro["ang_vel"], history, .006)
    now, ok_current = hold(ct, velocity, history, .2)
    past, ok_stale = hold(ct, velocity, history - .250, .2)
    query = shutter[:, None] + np.arange(12) * .001
    right = np.searchsorted(gt, query)
    bracketed = (right > 0) & (right < len(gt))
    right = right.clip(1, len(gt) - 1)
    left = right - 1
    span = gt[right] - gt[left]
    fraction = ((query - gt[left]) / span)[..., None]
    during = gyro["ang_vel"][left] + fraction * (gyro["ang_vel"][right] - gyro["ang_vel"][left])
    target = ((during[:, :-1] + during[:, 1:]) * .5).sum(axis=1)  # 1 ms steps, output mrad
    valid = (frame >= 2) & (ok_gyro & ok_current & ok_stale).all(axis=1)
    valid &= (bracketed & (span <= .006)).all(axis=1)
    sign = np.where(abs(now[:, :, 0]) > .05, np.sign(now[:, :, 0]), 0)
    motion_flat = motion.reshape(len(frame), -1)
    x = {"sensor": motion_flat, "current": np.c_[motion_flat, now.reshape(len(frame), -1)],
         "stale": np.c_[motion_flat, past.reshape(len(frame), -1)], "sign": np.c_[motion_flat, sign]}
    changed = abs(now[:, 0, 0] - now[:, -1, 0]) >= .10
    reversal = sign[:, 0] * sign[:, -1] < 0
    return dict(x={k: v[valid] for k, v in x.items()}, base=11 * motion[valid, -1],
                y=target[valid], changed=changed[valid], reversal=reversal[valid],
                total=len(frame), command_fresh=int((ok_current.all(axis=1) & (frame >= 2)).sum()))


def fit(rows, mode, penalty):
    x = np.concatenate([row["x"][mode] for row in rows])
    y = np.concatenate([row["y"] - row["base"] for row in rows])
    w = np.concatenate([np.full(len(row["y"]), 1. / (len(rows) * len(row["y"]))) for row in rows])
    mx, my = w @ x, w @ y
    sx = np.sqrt(w @ (x - mx) ** 2).clip(1.e-7)
    z = (x - mx) / sx
    coefficients = np.linalg.solve(z.T @ (w[:, None] * z) + penalty * np.eye(z.shape[1]),
                                   z.T @ (w[:, None] * (y - my)))
    return {k: v.tolist() for k, v in dict(mx=mx, my=my, sx=sx, coef=coefficients).items()}


def errors(row, mode, model):
    prediction = row["base"]
    if model:
        x = row["x"][mode]
        prediction = prediction + (x - model["mx"]) / model["sx"] @ model["coef"] + model["my"]
    return np.linalg.norm(row["y"] - prediction, axis=1)


def write_json(name, content):
    (HERE / name).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def freeze():
    spec = json.loads((ROOT / "grandtour_angular_schedule_protocol.json").read_text())
    training, validation = sorted(spec["train"]), sorted(spec["validation"])
    available = sorted(f.name for f in CACHE.iterdir() if all((f / (g + ".tar")).exists() for g in CHANNELS))
    test = sorted(set(available) - set(training + validation))
    train, val = [[examples(CACHE / f) for f in split] for split in (training, validation)]
    models, scores = {}, {}
    for mode in MODES:
        choices = {str(p): fit(train, mode, p) for p in PENALTIES}
        if mode == "sensor":
            choices["constant"] = None
        scores[mode] = {k: float(np.mean([errors(v, mode, model).mean() for v in val])) for k, model in choices.items()}
        chosen = min(choices, key=scores[mode].get)
        models[mode] = {"setting": chosen, "model": choices[chosen]}
    write_json("frozen.json", dict(train=training, validation=validation, holdout=test, val=scores, models=models,
                                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def compare(rows, subset):
    eligible = [r[subset] for r in rows.values() if r[subset] is not None]
    if not eligible:
        return {}
    rng = np.random.default_rng(391172)
    idx = rng.integers(len(eligible), size=(20000, len(eligible)))
    base = np.array([m["sensor"] for m in eligible])
    out = {}
    for key in (*MODES, "constant"):
        other = np.array([m[key] for m in eligible])
        diff = base - other
        denom = base[idx].mean(axis=1)
        rel = diff[idx].mean(axis=1) * 100 / denom
        out[key] = dict(mean_mrad=float(other.mean()), reduction_mrad=float(diff.mean()),
                        interval_mrad=np.quantile(diff[idx].mean(axis=1), [.025, .975]).tolist(),
                        relative_percent=float(100 * diff.mean() / base.mean()),
                        interval_percent=np.quantile(rel, [.025, .975]).tolist(),
                        positive_missions=int(np.sum(diff > 0)), missions=len(eligible))
    return out


def evaluate():
    spec = json.loads((HERE / "frozen.json").read_text())
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != spec["source_sha256"]:
        raise ValueError("Frozen scorer differs")
    rows = {}
    for f in spec["holdout"]:
        data = examples(CACHE / f)
        error = {mode: errors(data, mode, spec["models"][mode]["model"]) for mode in MODES}
        error["constant"] = errors(data, "sensor", None)
        event = data["changed"]
        rows[f] = dict(total=data["total"], command_fresh=data["command_fresh"], valid=len(event),
                       changed=int(event.sum()), reversals=int(data["reversal"].sum()),
                       all={k: float(v.mean()) for k, v in error.items()},
                       updates={k: float(v[event].mean()) for k, v in error.items()} if event.any() else None)
    write_json("results.json", dict(missions=rows, all=compare(rows, "all"), updates=compare(rows, "updates")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    args = parser.parse_args()
    freeze() if args.stage == "freeze" else evaluate()
