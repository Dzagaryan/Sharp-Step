"""Score the actual first 8 camera frames, including partially empty sensor histories."""
import copy
import csv
import sys
import numpy as np
import torch
from envrun import ROOT,OLD
from bank import source_for,predictor,motion_maps,encode,FLAGS
from fit_study import method,where,build_model,config
from evaluate_study import metrics
from deploy import inference_config
from interventions import record
from data import read,dump,source,fast,baseline,HISTORY_KEYS,noisy
import clearance

def padded(row):
    rec=record(row)
    with np.load(OLD/"normalization.npz") as z:
        sm=z["sm"].reshape(10,50).mean(axis=0);cm=z["cm"].reshape(10,21).mean(axis=0)
    sentinel=-10.0
    for g,items,suffix in (("imu",[(HISTORY_KEYS[0],sm[:6])],"measured_s"),
            ("proprioception",list(zip(HISTORY_KEYS[1:],[sm[7:31],sm[32:36],sm[37:49]])),"measured_s"),
            ("body_command",[("body_command_m_s_rad_s",cm[:3])],"issued_s"),
            ("joint_target",[("joint_target_issued_rad",cm[4:16])],"issued_s")):
        for key,val in items:
            arr=rec.z[key]
            rec.z[key]=np.concatenate([val.astype(arr.dtype).reshape(1,*arr.shape[1:]),arr])
        for t in (g+"_available_s",g+"_"+suffix):rec.z[t]=np.r_[sentinel,rec.z[t]]
    return rec

def build(split):
    src=source_for(split);rows=read(src/"routes.json")
    out=src/"coldstart";out.mkdir(exist_ok=True)
    for r in rows:
        dest=out/(r["key"]+".npz")
        if dest.exists():continue
        pos,centers,p,rot,v=clearance.imaging.geometry(src,{"clip_id":r["cid"],"scene_seed":r["scene"]})
        scene=read(src/"dataset"/r["key"]/"complete.json")
        v.bounds[2]-=scene.get("floor_lowered_m",0.)
        for i in scene["moved_props"]:
            box=v.boxes[i];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        v.call=clearance.imaging.fast_sharp()
        rec=padded(r);x=[];y=[];rows_obs=[]
        avail=rec.z["body_command_available_s"][1:];yaw=rec.z["body_command_m_s_rad_s"][1:,2];change=[]
        for i in range(8):
            v.paint(p[i],rot[i]);y.append(clearance.imaging.render.to_uint8(v.linear))
            ts,_=clearance.imaging.render.quadrature(centers[i:i+1],20,48)
            x.append(noisy(clearance.imaging.kernel(v,*pos(ts[0])),r["scene"],i))
            rows_obs.append(rec.frame(centers[i],True,True))
            close=centers[i]+.010
            change.append(np.any((avail[1:]<=close)&(avail[1:]>close-.1)&(abs(np.diff(yaw))>=.1)))
        truth=fast.truth(source(r),centers[:8])
        uv=2*baseline.projected_pixels(truth,1.)
        strength=np.linalg.norm(np.diff(uv,axis=1),axis=-1).sum(axis=1).mean(axis=-1)
        tmp=dest.with_suffix(".tmp.npz")
        np.savez(tmp,x=x,y=y,strength=strength,change=change,**{k:np.concatenate([obs[k] for obs in rows_obs]) for k in ("s","c","gyro")})
        tmp.replace(dest)

@torch.inference_mode()
def score(split):
    inference_config();src=source_for(split);lock=read(ROOT/"freeze.json")
    folder=ROOT/"cold-scores"/split;folder.mkdir(exist_ok=True,parents=True)
    rows=read(src/"routes.json")
    with np.load(OLD/"normalization.npz") as z:stats=[z[k].reshape(1,10,-1) for k in ("sm","sd","cm","cd")]
    def tensor(x):return torch.as_tensor(x,device="cuda",dtype=torch.float32)
    for arm,arch in lock["selected"].items():
        flags=FLAGS["on" if arm=="D" else "off"]
        for seed in lock["seeds"]:
            dest=folder/f"{arch}-{arm}.{seed}.native.csv"
            if dest.exists():continue
            net=build_model(arch).cuda().eval()
            net.load_state_dict(torch.load(where(arch,arm,seed)/"best.pt",map_location="cpu",weights_only=True))
            with dest.with_suffix(".tmp").open("w") as f:
                w=csv.writer(f);w.writerow(["family","route","kind","frame","strength","strong","change","mse","psnr","ssim"])
                for r in rows:
                    with np.load(src/"coldstart"/(r["key"]+".npz")) as z:
                        s,c=z["s"],z["c"]
                        if arm=="A":maps=np.tile(np.eye(3,dtype="f4"),(8,3,9,1,1) if arch=="inverse" else (8,9,1,1))
                        else:
                            pose=predictor("feature" if arch=="inverse" else method(arch),-1)(s,c,z["gyro"],flags)
                            maps=motion_maps(pose,arch=="inverse")
                        s,c,e=encode(s,c,stats,arm,flags)
                        x,y=[tensor(z[k]).permute(0,3,1,2)/255 for k in ("x","y")]
                        pred=net(x,tensor(np.zeros((8,2))),tensor(maps),tensor(s),tensor(c),tensor(e))
                        m,p,t=metrics(pred,y,True)
                        for j in range(8):w.writerow([r["family"],r["key"],r["kind"],j,z["strength"][j],int(z["strength"][j]>=4.37),int(z["change"][j]),m[j],p[j],t[j]])
            dest.with_suffix(".tmp").replace(dest)
if __name__=="__main__":
    (build if sys.argv[1]=="build" else score)(sys.argv[2])
