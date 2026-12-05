"""Go2 GS20 replay and deployment. The model input API receives RGB and delivered observations only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from data import HERE,HISTORY_KEYS,read,sensor_history,command_history,gyro_rates,integrated
from geometry import pose_maps,gyro_maps
from trajectory import predict
from models import Restoration
from author_scores import uint8

class Recording:
    """Load allowed signal streams once. Frame calls expose only delivered prefixes."""
    def __init__(self,file,wire=None,commands=True):
        self.z={}
        with np.load(file,allow_pickle=False) as archive:
            native=archive["time_s"]
            self.z["time_s"]=native
            for key in HISTORY_KEYS:
                arr=archive[key]
                self.z[key]=arr[0] if archive["imu"].ndim==3 else arr
            for group in ("imu","proprioception"):
                for suffix in ("available_s","measured_s"):
                    key=group+"_"+suffix
                    self.z[key]=archive[key] if key in archive else native
            if commands:
                for group,key in (("body_command","body_command_m_s_rad_s"),("joint_target","joint_target_issued_rad")):
                    arr=archive[key]
                    self.z[key]=arr[0] if arr.ndim==3 else arr
                    for suffix in ("issued_s","available_s"):
                        tag=group+"_"+suffix;self.z[tag]=archive[tag]
        self.event=None
        if commands and wire and Path(wire).is_file():
            event=next(e for e in read(wire)["events"] if e["kind"]=="observer")
            raw=bytes.fromhex(event["hex"])
            assert hashlib.sha256(raw).hexdigest()==event["sha256"]
            self.event={"sim_s":event["sim_s"],"packet":json.loads(raw)}

    def frame(self,center,use_command,motion,native=False):
        close=center+.010
        z=self.z;sample={"time_s":np.empty(0)}
        for group,keys in (("imu",("imu",)),("proprioception",HISTORY_KEYS[1:])):
            arr=z[group+"_available_s"];n=arr.searchsorted(close+1e-12,side="right")
            for key in (*keys,group+"_available_s",group+"_measured_s"):
                sample[key]=z[key][:n]
        centers=np.array([center]);ready=centers+.010
        obs={"s":sensor_history(sample,ready)}
        if use_command:
            for grp,key in (("body_command","body_command_m_s_rad_s"),("joint_target","joint_target_issued_rad")):
                n=z[grp+"_available_s"].searchsorted(close+1e-12,side="right")
                for name in (key,grp+"_available_s",grp+"_issued_s"):sample[name]=z[name][:n]
            event=self.event if self.event and self.event["sim_s"]<=close+1e-12 else None
            obs["c"]=command_history(sample,ready,event)
        if motion or native:
            rates=gyro_rates(sample,centers)
            if motion:obs["gyro"]=integrated(rates)
            if native:obs["gyro11"]=rates.astype("f4")
        return obs

class Pipeline:
    def __init__(self,name):
        selected=read(HERE/"selection.json")
        key=selected.get(name,selected["main"].get(name,name))
        candidate=selected["candidates"][key];self.key=key
        kind,self.arm,width=candidate["config"];self.kind=kind
        self.end=kind.startswith("end");self.trajectory=self.arm>=2 and not self.end
        self.native=kind=="gyro" and self.arm>=3
        with np.load(HERE/"normalization.npz") as f:self.norm={k:f[k] for k in f}
        self.method=read(HERE/"predictors/selection.json")["method"]
        self.model=Restoration(kind,self.arm,len(self.norm["sm"]),len(self.norm["cm"]),width)
        checkpoint=HERE/"weights"/key/(candidate["phase"]+".pt")
        with checkpoint.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==candidate["sha256"]
        self.model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        self.model.eval().cuda()
        self.xy=torch.zeros(1,2,device="cuda")
        self.empty=torch.empty(0,device="cuda")
        self.zero_cmd=torch.zeros(1,len(self.norm["cm"]),device="cuda")

    def normalized(self,obs,key):
        channels=obs[key].reshape(1,-1)
        return torch.from_numpy(np.clip((channels-self.norm[key+"m"])/self.norm[key+"d"],-8,8)).cuda()

    @torch.inference_mode()
    def restore(self,img,recording,center,command_pose=None,direct=True,diagnostic_pose=None):
        arm=self.arm
        path_command=arm==4 if command_pose is None else command_pose
        need_command=(self.trajectory and path_command and diagnostic_pose is None) or (arm==4 and direct)
        obs=recording.frame(center,need_command,self.trajectory and diagnostic_pose is None,self.native) if arm>=2 else {}
        pose=None;pm=self.empty;gm=self.empty
        if self.trajectory:
            pose=predict(obs,"C" if path_command else "S",self.method)[0] if diagnostic_pose is None else diagnostic_pose
            pm=torch.from_numpy(pose_maps(pose[None])).cuda()
        if self.native:gm=torch.from_numpy(gyro_maps(obs["gyro11"])).cuda()
        s=self.normalized(obs,"s") if arm>=3 else self.empty
        c=self.normalized(obs,"c") if arm==4 and direct else self.zero_cmd
        x=torch.from_numpy(np.array(img,copy=True)).permute(2,0,1)[None].float().cuda()/255
        y,_=self.model(x,self.xy,pm,gm,s,c)
        return uint8(y)[0],pose

def registered_input(key,frame,need_record=True,commands=True):
    from clearance import pixels
    r=next(r for r in read(HERE/"routes.json") if r["key"]==key)
    imgs=np.load(pixels(r)/"raw.npy",mmap_mode="r");j=r["ids"].index(frame)
    file=Path(r["motion"])
    rec=Recording(file,file.parents[1]/"wire.json",commands) if need_record else None
    return imgs[j],rec,(frame+.5)/30

def main():
    from PIL import Image
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="best");p.add_argument("--route");p.add_argument("--frame",type=int)
    p.add_argument("--motion");p.add_argument("--wire");p.add_argument("--input-rgb");p.add_argument("--center-s",type=float)
    p.add_argument("--output",required=True);a=p.parse_args()
    pipe=Pipeline(a.model)
    if a.route:
        if a.frame is None:p.error("--route requires --frame")
        img,rec,center=registered_input(a.route,a.frame,pipe.arm>=2,pipe.arm==4)
    else:
        if a.input_rgb is None or a.center_s is None:p.error("provide a linear RGB8 PNG and exposure center")
        if pipe.arm>=2 and not a.motion:p.error("this model requires the motion recording")
        img=np.asarray(Image.open(a.input_rgb).convert("RGB"));center=a.center_s
        rec=Recording(a.motion,a.wire,pipe.arm==4) if pipe.arm>=2 else None
    if img.shape!=(216,384,3):p.error("Go2 GS20 calibration expects 384 x 216 RGB")
    y,_=pipe.restore(img,rec,center)
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(y).save(target)
    print(pipe.key,target)
if __name__=="__main__":
    torch.set_num_threads(2);main()
