from pathlib import Path
import json
import sys
import h5py
import hdf5plugin
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE/"go2-motor-pixels"))
import sensor as old

LAGS = np.array([0., .02, .05, .1])
GROUPS = ("original", "instruments", "previous", "legs", "wheel_packet", "all", "one_packet")


def load():
    data, K = old.source_data()
    with h5py.File(old.C/"short/data.h5") as h:
        for name, keys in {
            "low_state": ("motor_q","motor_dq","motor_tau","imu_gyroscope","imu_accelerometer"),
            "controller": ("lx","ly","rx","ry","keys"),
            "sport": ("mode",),
            "low_cmd": ("motor_q","motor_dq"),
        }.items():
            channel = h["robot"][name]
            data[name] = {k: channel[k][:] for k in ("t", *keys)}
    out = data["low_cmd"]
    first = np.r_[True, (np.abs(np.diff(out["motor_q"][:, :12].astype("f8"), axis=0)) > 1e-6).any(axis=1)]
    data["change_ids"] = np.flatnonzero(first)
    return data, K


def take(clock, query, values):
    if not len(clock):
        return np.zeros((*query.shape, values.shape[-1]), dtype=values.dtype), np.full(query.shape,3.)
    ids = np.searchsorted(clock, query, side="right") - 1
    safe = np.maximum(0, ids)
    available = ids >= 0
    age = np.where(available, query - clock[safe], 3.).clip(0, 3.)
    val = values[safe]
    return np.where(available[..., None], val, 0), age


def parts(data, times):
    times = np.asarray(times)
    cut = times - .0025
    stamps = cut[:, None] - LAGS
    legacy = old.feats(data, times)
    low = data["low_state"]
    wheels = low["motor_q"][:,12:16]
    dx = np.vstack([np.zeros((1,4)), np.diff(wheels, axis=0)])
    raw = np.c_[dx, low["motor_dq"][:,12:16], low["motor_tau"][:,:16], low["imu_gyroscope"], low["imu_accelerometer"]]
    state, age = take(low["t"], stamps, raw)
    joystick = data["controller"]
    stick = np.column_stack([joystick[k] for k in ("lx","ly","rx","ry")])
    bits = ((joystick["keys"][:,None] >> np.arange(16)) & 1)
    control, ca = take(joystick["t"], stamps, np.c_[stick, bits])
    status = data["sport"]
    mode, ma = take(status["t"], stamps, (status["mode"][:,None] == np.arange(16)).astype("f4"))
    def flat(v):
        return v.reshape(len(times), -1)
    common = np.column_stack((legacy["x"], flat(state), flat(control), flat(mode), age, ca, ma))
    feed = data["low_cmd"]
    idx = np.searchsorted(feed["t"], cut, side="right") - 1
    assert (idx >= 1).all()
    ids = data["change_ids"]
    which = np.searchsorted(ids, idx, side="right") - 1
    assert (which >= 0).all()
    indices = which[:,None] - np.arange(1,5)[None]
    before = ids[np.maximum(0, indices)]
    latest = ids[which]
    last_time = feed["t"][latest]
    before_t = feed["t"][before]
    valid = indices >= 0
    default = legacy["x"][:,-12:]
    prev_q = np.where(valid[...,None], feed["motor_q"][before,:12], default[:,None,:])
    previous_interval = np.maximum(.001, before_t[:, 0] - before_t[:, 1])
    ratio = np.clip((last_time - before_t[:, 0])/previous_interval, 0, 3)
    extrapolation = np.where(valid[:, 1, None], (prev_q[:, 0]-prev_q[:, 1])*ratio[:, None], 0.)
    prior = np.column_stack((flat(prev_q-default[:,None,:]), extrapolation, np.where(valid, last_time[:,None]-before_t, 0.).clip(0, 2.),
                             (cut-last_time).clip(0, 2.), valid))
    # Wheel motor_q is a continuously increasing encoder value. Relative to the
    # last measured wheel q it describes an available packet rather than distance from departure.
    encoder, _ = take(low["t"], cut, wheels)
    current_w = np.column_stack((feed["motor_q"][idx,12:16]-encoder, feed["motor_dq"][idx,12:16]))
    xprev = np.c_[common, prior]
    new_q = feed["motor_q"][idx,:12] - prev_q[:,0]
    one_old = feed["motor_q"][idx-1,:12] - prev_q[:,0]
    cur = np.c_[new_q, legacy["current"]]
    # Historical lags in legacy.current also contain repeats of the latest
    # numerical value. Reconstruct withheld history from data as known just before that change.
    lags = cut[:,None] - old.LAGS
    old_ids = np.minimum(np.searchsorted(feed["t"], lags, side="right")-1, (latest-1)[:,None])
    past_q = np.where((old_ids>=0)[...,None],feed["motor_q"][np.maximum(0,old_ids),:12],default[:,None,:])
    xprev = np.c_[xprev, flat(past_q-default[:,None,:])]
    # One physical packet held out: history observed up to the preceding publication.
    single_ids = np.minimum(np.searchsorted(feed["t"], lags, side="right")-1, (idx-1)[:,None])
    single_q = feed["motor_q"][np.maximum(0,single_ids),:12]
    arms = {"original": legacy["x"], "instruments": common, "previous": xprev,
            "legs": np.c_[xprev, cur], "wheel_packet": np.c_[xprev, current_w],
            "all": np.c_[xprev, current_w, cur],
            "one_packet": np.c_[xprev, one_old, flat(single_q-default[:,None,:])]}
    info = {"age": cut-last_time, "changed_last_message": (np.abs(new_q-one_old) > 1.e-6).any(axis=1),
            "updated_norm": np.linalg.norm(new_q, axis=1), "gyro": legacy["w"],
            "max_stamp": feed["t"][idx]}
    return arms, info
