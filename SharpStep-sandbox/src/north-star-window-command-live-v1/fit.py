"""Separate identical TRAIN threshold search for each modality-specific frozen motion head."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
PROJECT=RUNS.parent
sys.path[:0]=[str(PROJECT),str(PROJECT/"control_gs"),str(RUNS/"north-star-command-live-dev-v1"),str(RUNS/"north-star-absolute-shutter-dev-v1")]
from policy import proxy,lock_time
from heads import IssuedHead, WEIGHTS
from servo_motion import ServoMotion


def create(arm):
    if arm not in ("B","A","C"):raise ValueError(arm)
    with np.load(WEIGHTS/f"forty-{arm}.npz") as z:
        params=tuple(z[k] for k in ("mean","scale","weights","intercept"))
    if arm in ("B","A"):return IssuedHead(arm,params)
    obj=ServoMotion();obj.models["open","C_joint"]=params
    return obj


def fit():
    folders=RUNS/"north-star-absolute-shutter-dev-v1"/"train-pairs"
    r=[]
    for file in sorted(folders.glob("*.json")):
        labels=json.loads(file.read_text())
        with np.load(RUNS/"go2-gs-corpus-v1"/"motion"/(file.stem+".npz")) as f:
            t=f["time_s"];imu=f["imu"];q=f["joints"];contacts=f["contacts_n"]
            cb=f["body_command_available_s"];cj=f["joint_target_available_s"];body=f["body_command_m_s_rad_s"];target=f["joint_target_issued_rad"]
            np.testing.assert_allclose(cb,cj,atol=1e-7)
        for lab in labels:
            center=(lab["frame"]+.5)/30;lock=lock_time(center)
            scores={}
            for arm in ("B","A","C"):
                head=create(arm)
                if arm=="C":
                    for j in np.flatnonzero(t<=lock+1e-10):head.telemetry(t[j],imu[j,:3],imu[j,3:],q[j,:12],q[j,12:],contacts[j])
                for j in np.flatnonzero(cb<=lock+1e-10):
                    head.channels["cmd"].add(cb[j],body[j])
                    if arm!="B":head.channels["target"].add(cj[j],target[j])
                pose=head.predict(center,lock,"C_joint")
                assert head.last_valid
                scores[arm]=proxy(pose)
            r.append(dict(clip=file.stem,seed=lab["seed"],frame=lab["frame"],psnr=lab["psnr"],scores=scores))
    assert len(r)==160 and len({x["seed"] for x in r})==40
    a=np.array([[x["psnr"]["2"],x["psnr"]["8"]] for x in r])
    out={}
    for arm in ("B","A","C"):
        scores=np.array([x["scores"][arm] for x in r]);u=np.unique(scores)
        cuts=np.r_[np.nextafter(u[0],-np.inf),(u[:-1]+u[1:])/2,np.nextafter(u[-1],np.inf)]
        metric=np.array([np.where(scores>=v,a[:,0],a[:,1]).mean() for v in cuts])
        ix=np.flatnonzero(np.isclose(metric,metric.max(),rtol=0,atol=1e-12))[-1]
        out[arm]=dict(threshold=float(cuts[ix]),train_db=float(metric[ix]),short=int((scores>=cuts[ix]).sum()),weight_sha=hashlib.sha256((WEIGHTS/f"forty-{arm}.npz").read_bytes()).hexdigest())
    return dict(heads=out,rows=r)

if __name__=="__main__":
    (ROOT/"thresholds.json").write_text(json.dumps(fit(),indent=2,allow_nan=False)+"\n")
