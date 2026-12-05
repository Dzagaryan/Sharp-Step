"""Fit 10 ms rigid-motion prediction using only packages delivered by the early shutter close."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
CORPUS = RUNS / "go2-gs-corpus-v1"
BRIDGE = RUNS / "north-star-fresh-gs20-motion-dev-v1"
sys.path.insert(0, str(RUNS / "north-star-original-pre-blur-v1"))
import study

SIGNALS = {"B": ("B",), "S": ("imu", "joints", "feet"), "F": ("imu", "joints", "feet", "B", "J")}


def transform(t, p, q, centers):
    interp = Slerp(t, Rotation.from_quat(q[:, [1,2,3,0]]))
    prev, now = interp(centers - .010), interp(centers)
    def position(stamps):
        return np.stack([np.interp(stamps, t, v) for v in p.T], axis=1)
    xyz = prev.inv().apply(position(centers) - position(centers-.010))
    return np.column_stack((xyz, (prev.inv()*now).as_rotvec()))


def make_features(streams, centers, verify):
    cutoff = centers - .006
    arrays = {}
    for name, (t, v) in streams.items():
        assert len(t)==len(v) and np.all(np.diff(t)>=0)
        arrays[name] = study.features(t,v,cutoff)
        if verify:
            for i,lock in enumerate(cutoff):
                prefix = t<=lock
                np.testing.assert_array_equal(arrays[name][i],study.features(t[prefix],v[prefix],cutoff[i:i+1])[0])
    return {mode:np.column_stack([arrays[name] for name in names]) for mode,names in SIGNALS.items()}


def ridge(x,y):
    mean,scale=x.mean(0),x.std(0)
    scale[scale<1.e-9]=1
    z=(x-mean)/scale
    gram=z.T@z
    gram.flat[::len(gram)+1]+=.01*len(y)
    intercept=y.mean(0)
    return mean,scale,solve(gram,z.T@(y-intercept),assume_a="pos"),intercept


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((CORPUS/"manifest.json").read_text())
    xx, yy={k:[] for k in SIGNALS}, []
    for m in manifest["clips"]:
        if m["split"]!="train":
            continue
        with np.load(CORPUS/m["motion"]) as z:
            assert hashlib.sha256((CORPUS/m["motion"]).read_bytes()).hexdigest()==m["inputs_sha256"][m["clip_id"]+".npz"]
            centers=z["reference_s"]
            streams={k:(z[t],z[v]) for k,t,v in (("imu","imu_available_s","imu"),("joints","proprioception_available_s","joints"),
                     ("feet","proprioception_available_s","contacts_n"),("B","body_command_available_s","body_command_m_s_rad_s"),
                     ("J","joint_target_available_s","joint_target_issued_rad"))}
            x=make_features(streams,centers,False)
            yy.append(transform(z["time_s"],z["camera_position_m"],z["camera_orientation_wxyz"],centers))
            for k in SIGNALS:
                xx[k].append(x[k])
    assert len(yy)==40 and len(np.concatenate(yy))==6000
    fit={k:ridge(np.concatenate(v),np.concatenate(yy)) for k,v in xx.items()}
    np.savez(out/"coefficients.npz",**{k+"_"+str(i):arr for k,params in fit.items() for i,arr in enumerate(params)})
    for m in json.loads((BRIDGE/"design.json").read_text())["clips"]:
        name=m["clip_id"]
        with np.load(BRIDGE/"physical"/name/"physics/trajectory.npz") as z:
            t=z["time_s"]
            streams={k:(t,z[v][0]) for k,v in (("imu","imu"),("joints","joints"),("feet","contacts_n"))}
            for k,v,clock in (("B","body_command_m_s_rad_s","body_command_available_s"),("J","joint_target_issued_rad","joint_target_available_s")):
                data=z[v]
                streams[k]=(z[clock].ravel(), data[0] if data.ndim==3 else data)
            centers=(np.arange(150)+.5)/30
            x=make_features(streams,centers,True)
            src={k:(x[k]-a)/s@w+b for k,(a,s,w,b) in fit.items()}
            np.savez(out/(name+".npz"),**src,center=centers,cutoff=centers-.006,
                     missing_any_history=[not all(np.any(stamps<=c-.006-.120) for stamps,_ in streams.values()) for c in centers])


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE/"predictions");run(ap.parse_args().out)
