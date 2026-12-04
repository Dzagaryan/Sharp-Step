"""Disentangle direct restoration on fixed pixels from changes in the executed visual trajectory."""
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from photon_servo import PhotonServo
from render import write_json
from score_visual_servo import image_metrics

STAND=Path(__file__).resolve().parents[1]
RUNS=STAND/"runs"
SOURCE=RUNS/"north-star-live-confirm-v1"
OUT=RUNS/"north-star-common-rgb-v1"

def replay(path,mode,scene_seed):
    with np.load(path/"vision/frames.npz") as f:
        images={k:f[k] for k in f.files}
    n=len(images["raw"])
    with tempfile.TemporaryDirectory(prefix="sharpstep-pixel-ablation-") as temp:
        model=PhotonServo(temp,scene_seed,"sensor",n,capture="fixed8",restoration=mode,light=1000)
        with np.load(path/"physics/trajectory.npz") as z:
            command={round(t*200):i for i,t in enumerate(z["body_command_policy_use_s"]) if t>=-1e-9}
            ts=z["time_s"]; imu=z["imu"][0];states=z["joints"][0];forces=z["contacts_n"][0]
            feet=z["foot_position_b_m"][0];body=z["body_command_m_s_rad_s"][0];joints=z["joint_target_issued_rad"][0]
        for j,t in enumerate(ts):
            model.telemetry(t,imu[j,:3],imu[j,3:],states[j,:12],states[j,12:],forces[j])
            model.stance(t,feet[j],forces[j])
            model.prepare_exposures(t)
            if j in command:
                k=command[j]
                model.issued(t,body[k],joints[k])
        restored=np.stack([model.restored_image({"index":i,"raw":frame},None) for i,frame in enumerate(images["raw"])])
    return images,restored

def main():
    d=json.loads((SOURCE/"design.json").read_text())
    records=[];proof=[]
    for c in d["clips"]:
        root=SOURCE/c["clip_id"]/"1000"
        for mode in ("photon_s","photon_c"):
            own=root/f"fixed8-{mode}"
            im,out=replay(own,mode,c["scene_seed"])
            own_diff=np.abs(im["output"].astype("i2")-out.astype("i2"))
            proof.append({"clip":c["clip_id"],"mode":mode,"max":int(own_diff.max()),
                          "different_pixels":int(np.any(own_diff!=0,axis=3).sum())})
        item={"seed":c["seed"],"surface":c["surface"],"methods":{}}
        for mode in ("photon","photon_s","photon_c"):
            im,out=replay(root/"fixed8-photon_raw",mode,c["scene_seed"])
            values=image_metrics(dict(im,output=out))
            item["methods"]["raw"]=values["raw"]
            item["methods"][mode]=values["output"]
        records.append(item)
    assert max(p["max"] for p in proof)==0, proof
    rng=np.random.default_rng(265911)
    terrain=np.asarray([r["surface"] for r in records])
    draws=np.column_stack([rng.choice(ii,(9999,len(ii))) for name in sorted(set(terrain)) if len(ii:=np.flatnonzero(terrain==name))])
    scores={}
    for rival in ("raw","photon","photon_s"):
        gain={}
        for k,sign in (("endpoint_px_at_192",-1),("mean_frame_psnr_db",1),("retained_fraction",1)):
            vals=np.array([sign*(r["methods"]["photon_c"][k]-r["methods"][rival][k]) for r in records])
            gain[k]={"mean":float(vals.mean()),"descriptive_95":np.quantile(vals[draws].mean(axis=1),[.025,.975]).tolist()}
        scores[rival]=gain
    write_json(OUT/"results.json",{"fixed_trajectories":len(records),"identical_image_centers":sum(d["frames"] for _ in records),
                     "same_method_replay":proof,"C_gain_on_fixed_pixels":scores,"routes":records})
if __name__=="__main__":
    cv2.setNumThreads(1);main()
