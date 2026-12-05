"""Train causal camera-motion and plan corrections independently for both clocks."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
ORDINARY = RUNS / "go2-gs-corpus-v1"
DEV = RUNS / "north-star-fast-turn-preview-physics-dev-v1"
TEST = RUNS / "north-star-preview-shape-confirm-v1"
NODES = np.array([-.010, -.005, 0, .005, .010])
YAW_TIMES = np.array([-.240, -.160, -.120, -.080, -.040, -.020, 0., .010])
PORTS = {"slow": (20, .020), "fast": (1, 0.)}
PHASES = ("pre", "close")
TOL = 1e-12


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_streams(path, index=None):
    keys = ("imu", "joints", "contacts_n", "camera_position_m", "camera_orientation_wxyz")
    with np.load(path) as z:
        data = {k: z[k] if index is None else z[k][index] for k in keys}
        data["time_s"] = z["time_s"]
    assert np.allclose(np.diff(data["time_s"]), .005)
    return data


def packet(directory):
    event = next(e for e in read(directory/"wire.json")["events"] if e["kind"] == "observer")
    raw = bytes.fromhex(event["hex"])
    assert hashlib.sha256(raw).hexdigest() == event["sha256"]
    assert json.loads(raw) == event["packet"]
    return event


def cutoffs(centers, phase):
    if phase == "pre":
        return np.floor((centers-.020)*200+1e-8)/200
    return centers + .010


def truth(data, centers):
    at = centers[:,None] + NODES
    times = data["time_s"]
    p = np.stack([np.interp(at,times,col) for col in data["camera_position_m"].T],axis=-1)
    q = data["camera_orientation_wxyz"]
    rotations = Slerp(times,Rotation.from_quat(q[:,[1,2,3,0]]))(at.ravel())
    matrix = rotations.as_matrix().reshape(len(centers),5,3,3)
    inverse = matrix[:,2].transpose(0,2,1)
    position = np.einsum("bij,bkj->bki",inverse,p-p[:,2:3])
    rotvec = Rotation.from_matrix((inverse[:,None]@matrix).reshape(-1,3,3)).as_rotvec().reshape(-1,5,3)
    return np.concatenate((position,rotvec),axis=2)


def observe(times, values, lag, cut, history):
    query = cut[:,None] - np.asarray(history)
    ix = np.searchsorted(times+lag,query+TOL,side="right")-1
    assert ix.min() >= 0 and np.all(times[ix]+lag<=query+TOL)
    return values[ix], query-times[ix]


def gyro_prior(times, omega, lag, centers, cut):
    # Each 5 ms subinterval contains at most one new measurement strictly inside it.
    last = np.searchsorted(times+lag,cut+TOL,side="right")-1
    assert last.min() >= 0
    nodes = centers[:,None] + NODES
    rot = Rotation.identity(len(centers))
    path = [rot.as_matrix()]
    for lo,hi in zip(nodes.T[:-1],nodes.T[1:]):
        ix = np.minimum(np.searchsorted(times, lo+TOL, side="right")-1,last)
        assert ix.min() >= 0
        nxt = np.minimum(ix+1,last)
        switch = np.where(nxt>ix,np.clip(times[nxt],lo,hi),hi)
        assert np.all(times[nxt]+lag<=cut+TOL)
        # The archived scalar integrator multiplies its float32 IMU vector
        # by a Python/NumPy scalar at the measurement precision.
        rot = rot * Rotation.from_rotvec(omega[ix]*(switch-lo).astype(omega.dtype)[:,None])
        rot = rot * Rotation.from_rotvec(omega[nxt]*(hi-switch).astype(omega.dtype)[:,None])
        path.append(rot.as_matrix())
    m = np.stack(path,axis=1)
    relative = m[:,2].transpose(0,2,1)[:,None]@m
    p = np.zeros((len(centers),5,6))
    p[:,:,3:] = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(-1,5,3)
    return p


def features(data, centers, cut, profile):
    stride,delay = PORTS[profile]
    t = data["time_s"]
    ti,imu = t[::stride],data["imu"][::stride]
    measured, age = observe(ti,imu,delay,cut,[0.,.005,.010,.020,.040,.080,.120,.200])
    joints, j_age = observe(t[::4],data["joints"][::4],.020,cut,[0,.020,.040,.080,.120])
    stance, s_age = observe(t[::2],data["contacts_n"][::2],.005,cut,[0,.020,.040,.080,.120])
    stance = stance.clip(0,200)
    cols = [measured,age,joints,j_age,np.diff(joints[:,:,:12],axis=1),stance,s_age,np.diff(stance,axis=1)]
    x = np.column_stack([a.reshape(len(cut),-1) for a in cols])
    return x, gyro_prior(ti,imu[:,:3],delay,centers,cut), measured[:,0,2]


def plan_features(centers, cut, yaw, receipt):
    if receipt is None:
        return np.zeros((len(cut),len(YAW_TIMES)))
    cmd = receipt["packet"]
    times = centers[:,None]+YAW_TIMES
    active = (times>=cmd["apply_sim_s"]-TOL)&(times<cmd["end_sim_s"]-TOL)
    return ((cut>=receipt["sim_s"]-TOL)[:,None] * active *
            (float(cmd["yaw_rad_s"])-yaw[:,None]))


def ridge(x,y,center=True):
    mean = x.mean(0) if center else np.zeros(x.shape[1])
    bias = y.mean(0) if center else np.zeros(y.shape[1])
    scale = np.sqrt(np.mean((x-mean)**2,axis=0)).clip(1e-6)
    a = (x-mean)/scale
    w = np.linalg.solve(a.T@a + len(x)*.03*np.eye(a.shape[1]), a.T@(y-bias))
    return dict(mean=mean,bias=bias,scale=scale,weight=w)


def evaluate_head(x,model):
    return (((x-model["mean"])/model["scale"])@model["weight"]+model["bias"]).reshape(-1,5,6)


def sensor(ready,reg,gains):
    x,prior,_ = ready
    return prior + evaluate_head(x,reg)*gains[None,None,:]


def ordinary(split):
    return [s for s in read(ORDINARY/"design.json")["clips"] if s["split"]==split]


def training_series():
    for split in ("train","validation"):
        for s in ordinary(split):
            yield split,load_streams(ORDINARY/"motion"/(s["clip_id"]+".npz")),None
    for s in read(DEV/"design.json")["clips"]:
        work = DEV/"physical"/s["clip_id"]
        yield "train",load_streams(work/"physics/trajectory.npz",0),s["family"]


def train():
    test_seeds = {s["seed"] for s in read(TEST/"design.json")["clips"]}
    development_seeds = {s["seed"] for s in read(DEV/"design.json")["clips"]}
    all_ordinary = {s["seed"] for s in read(ORDINARY/"design.json")["clips"]}
    assert len(test_seeds)==9 and len(development_seeds)==3 and len(all_ordinary)==60
    assert not (test_seeds & (development_seeds|all_ordinary)) and not (all_ordinary&development_seeds)
    centers = (np.arange(9,150)+.5)/30
    cell = [(pr,ph) for pr in PORTS for ph in PHASES]
    rows = {(pr,ph,s):[] for pr,ph in cell for s in ("train","validation")}
    for split,data,_ in training_series():
        y = truth(data,centers)
        for pr,ph in cell:
            x,prior,_ = features(data,centers,cutoffs(centers,ph),pr)
            rows[pr,ph,split].append((x,y-prior))
    dev = {}
    for s in read(DEV/"design.json")["clips"]:
        d = DEV/"physical"/s["clip_id"]
        dev.setdefault(s["family"],[]).append((load_streams(d/"physics/trajectory.npz",0),packet(d)))
    store,log = {},{}
    for pr,ph in cell:
        x,y = map(np.concatenate,zip(*rows[pr,ph,"train"]))
        base = ridge(x,y.reshape(len(x),-1))
        xv,yv = map(np.concatenate,zip(*rows[pr,ph,"validation"]))
        residual = evaluate_head(xv,base)
        gains = []
        for s in (slice(0,3),slice(3,6)):
            rr,yy = residual[:,:,s],yv[:,:,s]
            gains.extend([float(np.clip(np.sum(rr*yy)/max(np.sum(rr*rr),1e-16),0,1))]*3)
        gains = np.asarray(gains)
        xp, yp = [], []
        for fam,branches in dev.items():
            assert len(branches)==3
            xx,yy = [],[]
            for data,receipt in branches:
                c = receipt["packet"]["apply_sim_s"] + np.arange(-8,29)*.005
                cut = cutoffs(c,ph)
                ready = features(data,c,cut,pr)
                xx.append(plan_features(c,cut,ready[2],receipt))
                yy.append(truth(data,c)-sensor(ready,base,gains))
                late = dict(receipt,sim_s=float(cut.max()+1))
                assert np.count_nonzero(plan_features(c,cut,ready[2],late))==0
            for dest,group in [(xp,xx),(yp,yy)]:
                v = np.array(group)
                dest.extend(v-v.mean(0,keepdims=True))
        px,py = np.concatenate(xp),np.concatenate(yp)
        response = ridge(px,py.reshape(len(py),-1),center=False)
        name = f"{pr}-{ph}"
        for label,model in [("base",base),("plan",response)]:
            for key,val in model.items():
                store[f"{name}-{label}-{key}"] = val
        store[f"{name}-gains"] = gains
        log[name] = dict(train_rows=len(x),validation_rows=len(xv),plan_rows=len(px),
                         translation_weight=float(gains[0]),rotation_weight=float(gains[3]))
    np.savez_compressed(HERE/"weights.npz",**store)
    write(HERE/"fit.json",dict(training=log,seeds_disjoint=True,dev_family_count=len(dev)))


def load_heads():
    result = {}
    with np.load(HERE/"weights.npz") as z:
        for pr in PORTS:
            for ph in PHASES:
                name = f"{pr}-{ph}"
                heads = [{k:z[f"{name}-{label}-{k}"] for k in ("mean","scale","bias","weight")}
                         for label in ("base","plan")]
                result[pr,ph] = (*heads,z[f"{name}-gains"])
    return result


if __name__ == "__main__":
    train()
