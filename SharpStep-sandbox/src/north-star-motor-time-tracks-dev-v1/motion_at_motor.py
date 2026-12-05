"""Estimate the camera transform from exposure center to the imminent actor tick."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from scipy.linalg import solve
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "go2-gs-corpus-v1"
LAGS = np.array([0., .020, .040, .080, .120])
INPUTS = {"J": ("body", "targets"), "S": ("imu", "joints", "contact"),
          "SJ": ("imu", "joints", "contact", "body", "targets")}


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def read(path):
    return json.loads(path.read_text())


def streams(z):
    def values(key):
        a = z[key]
        return a[0] if a.ndim == 3 else a
    t = z["time_s"]
    result = {}
    for key, field, stride, delay in (("imu", "imu", 20, .020), ("joints", "joints", 4, .020),
                                      ("contact", "contacts_n", 2, .005)):
        result[key] = t[::stride], t[::stride] + delay, values(field)[::stride]
    for key, field, clock in (("body", "body_command_m_s_rad_s", "body_command"),
                              ("targets", "joint_target_issued_rad", "joint_target")):
        result[key] = z[clock + "_issued_s"], z[clock + "_available_s"], values(field)
    return result


def features(channels, centers, ticks):
    query = ticks[:, None] - LAGS
    blocks = {}
    for name, (measured, available, values) in channels.items():
        ix = np.searchsorted(available, query - 1e-8, side="left") - 1
        assert np.all(ix >= 0) and np.all(available[ix] < query)
        v = values[ix].reshape(len(ticks), -1)
        blocks[name] = np.column_stack((v, query - measured[ix]))
    tau = (ticks - centers)[:, None]
    result = {}
    for name, fields in INPUTS.items():
        x = np.column_stack([blocks[field] for field in fields])
        result[name] = np.column_stack((x, tau, x * tau))
    return result


def poses(z, stamps):
    t = z["time_s"]
    p = z["camera_position_m"].reshape(-1, 3)
    q = z["camera_orientation_wxyz"].reshape(-1, 4)
    xyz = np.column_stack([np.interp(stamps, t, axis) for axis in p.T])
    rotation = Slerp(t, Rotation.from_quat(q[:, [1, 2, 3, 0]]))(stamps)
    return xyz, rotation


def fit(out):
    rows = {k: [] for k in INPUTS}
    labels, motions = [], {}
    for clip in read(CORPUS / "manifest.json")["clips"]:
        if clip["split"] != "train":
            continue
        path = CORPUS / clip["motion"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == clip["inputs_sha256"][path.name]
        motions[clip["clip_id"]] = digest
        with np.load(path) as z:
            c = z["reference_s"]
            c = c[(c > .25) & (c < z["time_s"][-1] - .065)]
            first = (np.floor(c / .020 + 1e-8) + 1) * .020
            ticks = (first[:, None] + np.array([0., .020, .040])).ravel()
            centers = np.repeat(c, 3)
            x = features(streams(z), centers, ticks)
            old_p, old_r = poses(z, centers)
            new_p, new_r = poses(z, ticks)
            delta = np.column_stack((old_r.inv().apply(new_p - old_p), (old_r.inv() * new_r).as_rotvec()))
            labels.append(delta / (ticks - centers)[:, None])
            for name in rows:
                rows[name].append(x[name])
    y = np.concatenate(labels)
    assert len(motions) == 40
    weights = {}
    for name, parts in rows.items():
        x = np.concatenate(parts)
        mu, sigma, bias = x.mean(0), x.std(0), y.mean(0)
        sigma[sigma < 1e-9] = 1.
        v = (x - mu) / sigma
        gram = v.T @ v
        gram.flat[::len(gram) + 1] += .01 * len(y)
        w = solve(gram, v.T @ (y - bias), assume_a="pos")
        for key, value in (("mean", mu), ("scale", sigma), ("weight", w), ("bias", bias)):
            weights[name + "_" + key] = value
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "model.npz", **weights)
    (out / "training.json").write_text(json.dumps({"clips": motions, "rows": len(y),
                                                   "dimensions": {k: v[0].shape[1] for k, v in rows.items()}}, indent=2) + "\n")


def infer(weights, inputs, horizon):
    return {k: (((x - weights[k+"_mean"]) / weights[k+"_scale"]) @ weights[k+"_weight"] + weights[k+"_bias"]) *
            horizon[:, None] for k, x in inputs.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    fit(p.parse_args().out)
