"""Compare published body commands to an enriched causal predictor on physical exposures."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as original

MODES = ("sensor", "body", "current", "stale")


def extra_features(folder):
    raw = original.load_channels(folder)
    frames = raw["hdr_front"]["timestamp"]
    origin = frames[0]
    frame = frames - origin
    shutter = frame - .0055
    history = (shutter - .025)[:, None] + np.array([-.100, -.040, -.015, 0.])
    gt = raw["stim320_imu"]["timestamp"] - origin
    ct = raw["anymal_command_twist"]["timestamp"] - origin
    motion, gyro_ok = original.hold(gt, raw["stim320_imu"]["ang_vel"], history, .006)
    _, now_ok = original.hold(ct, ct, history, .2)
    _, past_ok = original.hold(ct, ct, history - .250, .2)
    right = np.searchsorted(gt, shutter[:, None] + np.arange(12) * .001)
    bracket = (right > 0) & (right < len(gt))
    ir = right.clip(1, len(gt) - 1)
    shared = (frame >= 2) & (gyro_ok & now_ok & past_ok).all(axis=1)
    shared &= (bracket & (gt[ir] - gt[ir - 1] <= .006)).all(axis=1)
    h = history[shared]
    good = np.ones(len(h), dtype=bool)
    extra = []
    feet = ["LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"]
    channels = {"anymal_imu": ["ang_vel", "lin_acc"],
                "anymal_state_state_estimator": ["joint_positions", "joint_velocities",
                                                 *[f + "_contact" for f in feet],
                                                 *[f + "_wrench_force" for f in feet]]}
    for group, fields in channels.items():
        with tarfile.open(folder / (group + ".tar")) as archive:
            clock = original.zarr_array(archive, group + "/timestamp") - origin
            assert np.all(np.diff(clock) > 0)
            index, ok = original.hold(clock, np.arange(len(clock)), h, .020)
            good &= ok.all(axis=1)
            for field in fields:
                array = original.zarr_array(archive, group + "/" + field)
                assert len(array) == len(clock)
                selected = array[index].reshape(len(h), -1)
                good &= np.isfinite(selected).all(axis=1)
                extra.append(selected)
    return np.column_stack(extra), good, 11 * motion[shared, -1]


def row(folder):
    data = original.examples(folder)
    extra, good, anchor = extra_features(folder)
    np.testing.assert_array_equal(data["base"], anchor)
    x = data["x"]
    body = np.c_[x["sensor"], extra]
    features = {"sensor": x["sensor"], "body": body, "current": np.c_[x["current"], extra],
                "stale": np.c_[x["stale"], extra]}
    return dict(x={k: v[good] for k, v in features.items()}, base=data["base"][good], y=data["y"][good],
                event=data["changed"][good], n_before=len(good), total=data["total"])


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def freeze(split):
    train, val = [[row(original.CACHE / f) for f in split[name]] for name in ("train", "validation")]
    settings = {}
    validation = {}
    for mode in MODES:
        choices = {str(p): original.fit(train, mode, p) for p in original.PENALTIES}
        if mode == "sensor":
            choices["constant"] = None
        scores = {k: np.mean([original.errors(v, mode, m).mean() for v in val]) for k, m in choices.items()}
        key = min(scores, key=scores.get)
        settings[mode] = choices[key]
        validation[mode] = dict(scores=scores, picked=key, error=scores[key])
    best = min(("sensor", "body"), key=lambda name: validation[name]["error"])
    save("frozen.json", dict(models=settings, validation=validation, best_sensor=best, holdout=split["holdout"],
                            source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def evaluate():
    frozen = json.loads((HERE / "frozen.json").read_text())
    assert frozen["source"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = {}
    for name in frozen["holdout"]:
        data = row(original.CACHE / name)
        errors = {k: original.errors(data, k, m) for k, m in frozen["models"].items()}
        event = data["event"]
        rows[name] = dict(total=data["total"], prior=data["n_before"], valid=len(event),
                          changed=int(event.sum()), all={k: v.mean() for k, v in errors.items()},
                          updates={k: v[event].mean() for k, v in errors.items()} if event.any() else None)
    report = {}
    for subset in ("all", "updates"):
        part = [r[subset] for r in rows.values() if r[subset]]
        ix = np.random.default_rng(391172).integers(len(part), size=(20000, len(part)))
        report[subset] = {}
        for control in ("sensor", "body"):
            b = np.array([r[control] for r in part])
            group = {}
            for mode in MODES:
                a = np.array([r[mode] for r in part])
                gain = b - a
                resampled = gain[ix].mean(axis=1)
                group[mode] = dict(baseline_mrad=b.mean(), method_mrad=a.mean(), reduction_mrad=gain.mean(),
                                   pct=100 * gain.mean() / b.mean(), positive=int((gain > 0).sum()),
                                   ci_mrad=np.quantile(resampled, [.025, .975]).tolist(),
                                   ci_pct=np.quantile(100 * resampled / b[ix].mean(axis=1), [.025, .975]).tolist())
            report[subset][control] = group
    save("results.json", dict(best_on_val=frozen["best_sensor"], comparisons=report, missions=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(json.loads((HERE.parent / "frozen.json").read_text()))
    else:
        evaluate()
