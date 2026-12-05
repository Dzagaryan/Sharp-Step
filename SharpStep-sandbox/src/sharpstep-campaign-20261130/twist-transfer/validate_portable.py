"""Pack only inference inputs; compare isolated package with training-time history and batched estimates."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"twist-forecast"
sys.path.insert(0,str(OLD))
from sensor import load_sensor,estimate
from state import samples
from evaluate import state_descriptor
def build_packet(z):
    events={e["kind"]:e for e in z["events"]}
    p=events["observer"]["packet"]
    return dict(issued_s=p["issued_sim_s"],received_s=events["observer"]["sim_s"],apply_s=p["apply_sim_s"],
        end_s=p["end_sim_s"],twist=[p[k] for k in ("forward_m_s","left_m_s","yaw_rad_s")])
def pack(path,cut):
    with np.load(path) as a:
        t=a["time_s"]
        def feed(k,i,delay):
            return dict(measured_s=t[i],received_s=t[i]+delay,values=a[k][0,i])
        c=dict(measured_s=a["body_command_policy_use_s"],received_s=a["body_command_available_s"],values=a["body_command_m_s_rad_s"][0])
        return dict(imu=feed("imu",slice(None),0),joints=feed("joints",slice(None,None,4),.02),
            feet=feed("contacts_n",slice(None,None,2),.005),last_targets=feed("joint_target_rad",slice(None,None,4),.02),current_twist=c)
def verify():
    torch.set_num_threads(1)
    model,sc=load_sensor();before=json.loads((HERE/"design.json").read_text())
    old=json.loads((OLD/"design.json").read_text())
    with np.load(HERE/"response.npz") as f:
        w={k:f[k] for k in f}
    bundle=HERE/"sharpstep-go2-forecast.tar.gz"
    files=("__init__.py","predictor.py","temporal.pt","parameters.npz","README.md")
    with tarfile.open(bundle,"w:gz") as ar:
        for name in files:
            ar.add(HERE/"go2_forecast"/name,arcname="go2_forecast/"+name,recursive=False)
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        with tarfile.open(bundle) as ar:
            ar.extractall(tmp,filter="data")
        jobs=[(OLD,s) for s in old["clips"] if s["branch"] in ("mixed","wplus")][::5]
        jobs.extend((HERE,r) for i,r in enumerate(before["clips"]) if i%7==0 and (HERE/"physical"/r["clip_id"]/"complete.json").exists())
        data={};labels=[];res=[]
        for i,(root,s) in enumerate(jobs):
            base=root/"physical"/s["clip_id"]
            pp=build_packet(json.loads((base/"wire.json").read_text()))
            cut=pp["apply_s"]-.020
            traj=base/"physics/trajectory.npz";streams=pack(traj,cut)
            x,_,prior=samples(traj,[cut]);ctrl=estimate(x,prior,model,sc)[0]
            z=(state_descriptor(x)[0]-w["zm"])/w["zs"]
            slopes=w["bm"]+np.tensordot(z,w["bw"],axes=(0,0))
            changed=ctrl+np.tensordot(np.array(pp["twist"])-np.array(s["baseline"]),slopes,axes=(0,0))
            compare=dict(x=x[0],neutral=ctrl,result=changed)
            flat={k+"_"+field:a for k,v in streams.items() for field,a in v.items()}
            np.savez(tmp/f"inputs-{i}.npz",**flat,**compare)
            labels.append(dict(index=i,key=s["clip_id"],cut=cut,p=pp))
        (tmp/"jobs.json").write_text(json.dumps(labels))
        subprocess.run([sys.executable,"-I",str(HERE/"isolated.py"),str(tmp)],check=True,cwd=tmp)
        res=json.loads((tmp/"out.json").read_text())
    res.update(files={k:hashlib.sha256((HERE/"go2_forecast"/k).read_bytes()).hexdigest() for k in files},archive_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest())
    (HERE/"portable-verification.json").write_text(json.dumps(res,indent=2)+"\n")
if __name__=="__main__":
    verify()
