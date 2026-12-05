"""Matched fast motion estimators using the two actual controller packet streams."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fast-imu"))
import motion

HISTORY = np.asarray([0, .020, .040, .080, .120])
CHANNELS = (("body_command", "body_command_m_s_rad_s"), ("joint_target", "joint_target_issued_rad"))


def command_streams(path, index=None):
    streams = {}
    with np.load(path) as z:
        for name, key in CHANNELS:
            issued, available = z[name+"_issued_s"], z[name+"_available_s"]
            received = np.maximum(issued, available)
            assert np.all(np.diff(received) > 0)
            vals = z[key] if index is None else z[key][index]
            assert vals.ndim == 2 and len(vals) == len(issued)
            streams[name] = (issued, received, vals)
    return streams


def commands(streams, cut):
    parts = []
    when = cut[:, None] - HISTORY
    for issued, received, values in streams.values():
        ix = np.searchsorted(received, when + motion.TOL, side="right") - 1
        assert ix.min() >= 0 and np.all(issued[ix] <= when + motion.TOL)
        samples = values[ix]
        parts.extend((samples, when-issued[ix], np.diff(samples, axis=1)))
    return np.column_stack([a.reshape(len(cut), -1) for a in parts])


def source_paths():
    for split in ("train", "validation"):
        for s in motion.ordinary(split):
            yield split, s["seed"], motion.ORDINARY/"motion"/(s["clip_id"]+".npz"), None
    for s in motion.read(motion.DEV/"design.json")["clips"]:
        path = motion.DEV/"physical"/s["clip_id"]/"physics"/"trajectory.npz"
        yield "train", s["seed"], path, 0


def gains(target, pred):
    ans = []
    for sl in (slice(0,3), slice(3,6)):
        y, r = target[:,:,sl], pred[:,:,sl]
        ans.extend([np.clip(np.sum(y*r)/max(np.sum(r*r),1e-16),0,1)]*3)
    return np.asarray(ans)


def fit():
    centers = (np.arange(9,150)+.5)/30
    frozen = motion.load_heads()
    seeds = {sp:set() for sp in ("train","validation")}
    rows = {(phase,sp):[] for phase in motion.PHASES for sp in seeds}
    for split, seed, p, index in source_paths():
        seeds[split].add(seed)
        state = motion.load_streams(p,index)
        issued = command_streams(p,index)
        y = motion.truth(state,centers)
        for phase in motion.PHASES:
            cut = motion.cutoffs(centers,phase)
            x, prior, _ = motion.features(state,centers,cut,"fast")
            c = commands(issued,cut)
            rows[phase,split].append((x,c,y-prior))
    pack, log = {}, {}
    for phase in motion.PHASES:
        xa, ca, ya = map(np.concatenate,zip(*rows[phase,"train"]))
        xv, cv, yv = map(np.concatenate,zip(*rows[phase,"validation"]))
        for label, train, val in (("s",xa,xv), ("issued", np.column_stack([xa,ca]),np.column_stack([xv,cv]))):
            model = motion.ridge(train,ya.reshape(len(ya),-1))
            delta = motion.evaluate_head(val,model)
            g = gains(yv,delta)
            if label=="s":
                saved, _, oldg = frozen["fast",phase]
                err = max(np.max(abs(saved[k]-v)) for k,v in model.items())
                assert err<1e-8 and np.max(abs(oldg-g))<1e-10
            for k,v in model.items():
                pack[f"{phase}_{label}_{k}"] = v
            pack[f"{phase}_{label}_gain"] = g
            log[f"{phase}_{label}"] = dict(train=len(ya),validation=len(yv),features=train.shape[1],
                                          gains=g.tolist(),max_base_refit_diff=float(err) if label=="s" else None)
    sealed = {s["seed"] for s in motion.read(HERE.parent/"rgb-confirm/design.json")["clips"]}
    assert not seeds["train"] & seeds["validation"]
    assert not (seeds["train"]|seeds["validation"]) & sealed
    np.savez_compressed(HERE/"matched-weights.npz",**pack)
    motion.write(HERE/"fit.json",dict(models=log,split_seeds={k:sorted(v) for k,v in seeds.items()},
                                    disjoint_from_routes=True))


def predict(state, streams, centers, phase, weights):
    cut = motion.cutoffs(centers,phase)
    eligible = (cut >= state["time_s"][0]+.2-motion.TOL)
    t = state["time_s"]
    gyro = motion.gyro_prior(t,state["imu"][:,:3],0.,centers,cut)
    poses = {k:gyro.copy() for k in ("gyro","s","issued")}
    if eligible.any():
        ready = motion.features(state,centers[eligible],cut[eligible],"fast")
        c = commands(streams,cut[eligible])
        for label, inputs in (("s",ready[0]),("issued",np.column_stack([ready[0],c]))):
            pref = f"{phase}_{label}_"
            head = {k:weights[pref+k] for k in ("mean","scale","bias","weight")}
            poses[label][eligible] = motion.sensor((inputs,ready[1],None),head,weights[pref+"gain"])
    assert all(np.array_equal(p[~eligible],gyro[~eligible]) for p in poses.values())
    return poses, eligible


if __name__=="__main__":
    fit()
