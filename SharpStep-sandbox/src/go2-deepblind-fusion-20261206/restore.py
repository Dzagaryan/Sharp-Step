"""Restore a linear RGB8 Go2 exposure from the image and delivered robot packets."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from study_data import HERE, PREVIOUS, ARMS, IDENTITY, FLAGS, predictor, motion_maps
from data import HISTORY_KEYS
from pipeline import Recording
from fusion import Fusion, NAMES
from optical_fusion import OpticalFusion, NAMES2
from screen import configure, SEEDS

class RobotRestorer:
    def __init__(self, arch, arm, seed, use_commands_in_path=False):
        if arm not in ARMS:raise ValueError(arm)
        if use_commands_in_path and arm!="full":raise ValueError("Command-path diagnostic requires the full system")
        configure()
        self.use_p,self.use_c,self.use_s=ARMS[arm]
        self.path_flags=FLAGS["on" if use_commands_in_path else "off"]
        self.recipe=None
        if "__" in arch:
            from campaign_models import network, source, folder
            from selection import digest
            arm_weights="full_command_path" if use_commands_in_path else arm
            self.recipe=arch
            self.optical=source(arch)
            self.net=network(arch,arm_weights,seed)
            lock=HERE/"round3/freeze.json"
            if lock.is_file():
                file=folder(arch,arm_weights,seed)/"best.pt"
                archived=json.loads(lock.read_text())["files"].get(str(file))
                if archived and digest(file)!=archived:raise ValueError(file)
        else:
            if arch not in (*NAMES, *NAMES2):raise ValueError(f"Unknown adapter {arch}")
            self.optical=arch in NAMES2
            self.net=(OpticalFusion(arch) if self.optical else Fusion(arch)).cuda().eval()
            root=HERE/"round2" if self.optical else HERE
            if use_commands_in_path:root=root/"command-path"
            path=root/"fits"/f"{arch}-{arm}-{seed}"/"best.pt"
            self.net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        with np.load(PREVIOUS.parent/"go2-deblur-multimodal-20261204"/"normalization.npz") as f:
            self.sm,self.sd,self.cm,self.cd=[f[k].reshape(1,10,-1) for k in ("sm","sd","cm","cd")]
    def open(self,path,wire=None):
        if not (self.use_p or self.use_c or self.use_s):return None
        rec=Recording(path,wire,self.use_c)
        # The synthetic pre-history sample is a training mean. It is selected only
        # at timestamps earlier than the first real packet and has the same age as in scoring.
        sm=self.sm.mean((0,1));cm=self.cm.mean((0,1))
        initial=[("imu",[(HISTORY_KEYS[0],sm[:6])],"measured_s"),
                 ("proprioception",list(zip(HISTORY_KEYS[1:],[sm[7:31],sm[32:36],sm[37:49]])),"measured_s")]
        if self.use_c:
            initial.extend([("body_command",[("body_command_m_s_rad_s",cm[:3])],"issued_s"),
                            ("joint_target",[("joint_target_issued_rad",cm[4:16])],"issued_s")])
        for group,arrays,suffix in initial:
            for key,base in arrays:
                arr=rec.z[key]
                rec.z[key]=np.concatenate([base.astype(arr.dtype).reshape(1,*arr.shape[1:]),arr])
            for key in (group+"_available_s",group+"_"+suffix):rec.z[key]=np.r_[-10.,rec.z[key]]
        return rec
    @torch.inference_mode()
    def __call__(self,rgb,rec=None,center=None):
        if rgb.dtype!=np.uint8 or rgb.shape!=(216,384,3):raise ValueError("Expected 384 × 216 linear RGB8")
        args=rec.frame(center,self.use_c,self.use_p) if rec else {}
        s=args.get("s",np.zeros((1,10,50),"f4"));c=args.get("c",np.zeros((1,10,21),"f4"))
        pose = predictor("feature",-1)(s,c,args["gyro"],self.path_flags) if self.use_p else None
        maps = motion_maps(pose,False) if pose is not None else IDENTITY[None]
        if self.optical:
            if pose is None:
                rotation = IDENTITY[None]
            else:
                rotation_pose = pose.copy()
                rotation_pose[:,:,:3] = 0
                rotation = motion_maps(rotation_pose,False)
            maps = np.stack((maps,rotation),axis=1)
        s=np.clip((s-self.sm)/self.sd,-8,8) if self.use_s else np.zeros_like(s)
        c=np.clip((c-self.cm)/self.cd,-8,8) if self.use_c else np.zeros_like(c)
        def tensor(v):return torch.as_tensor(v,dtype=torch.float32,device="cuda")
        pic=tensor(rgb[None].copy()).permute(0,3,1,2).div_(255)
        values=(pic,tensor([[0,0]]),tensor(maps),tensor(s),tensor(c))
        if self.recipe:
            from campaign_models import predict
            out=predict(self.recipe,self.net,values)
        else:out=self.net(*values)
        return out[0].mul(255).clamp(0,255).round().byte().permute(1,2,0).cpu().numpy()
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arch",required=True);p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,default=SEEDS[0]);p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--motion",type=Path);p.add_argument("--wire",type=Path);p.add_argument("--center-s",type=float)
    p.add_argument("--commands-in-trajectory",action="store_true",help="Use weights trained with command-assisted trajectory prediction")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.arm!="rgb" and (args.motion is None or args.center_s is None):p.error("Provide --motion and --center-s")
    m=RobotRestorer(args.arch,args.arm,args.seed,args.commands_in_trajectory)
    rec=m.open(args.motion,args.wire)
    rgb=np.asarray(Image.open(args.rgb).convert("RGB"))
    Image.fromarray(m(rgb,rec,args.center_s)).save(args.output)
