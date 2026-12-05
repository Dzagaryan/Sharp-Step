"""Restoration of a single delivered RGB frame and causal robot observations."""
import argparse
from pathlib import Path
import torch
import numpy as np
from envrun import ROOT,OLD
from bank import predictor,encode,motion_maps,FLAGS
from fit_study import where,method,build_model,config
from pipeline import Recording
from author_scores import uint8

def inference_config():
    config()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False

class Restorer:
    def __init__(self,arch,arm,seed):
        self.arch,self.arm=arch,arm
        if "oracle" in arch:raise ValueError("oracle needs simulator labels and is diagnostic only")
        self.model=build_model(arch).cuda().eval()
        self.model.load_state_dict(torch.load(where(arch,arm,seed)/"best.pt",map_location="cpu",weights_only=True))
        self.predictor=predictor("feature" if arch=="inverse" else method(arch),-1) if arm!="A" else None
        with np.load(OLD/"normalization.npz") as f:self.stats=[f[k].reshape(1,10,-1) for k in ("sm","sd","cm","cd")]
    @torch.inference_mode()
    def restore(self,img,rec,center):
        cmd=self.arm=="D"; flags=FLAGS["on" if cmd else "off"]
        empty=lambda n:np.zeros((1,10,n),"f4")
        obs=rec.frame(center,cmd,True) if self.arm!="A" else {}
        s,c=obs.get("s",empty(50)),obs.get("c",empty(21))
        if self.predictor:
            pose=self.predictor(s,c,obs["gyro"],flags)
            maps=motion_maps(pose,self.arch=="inverse")
        else:
            shape=(1,3,9,1,1) if self.arch=="inverse" else (1,9,1,1)
            maps=np.tile(np.eye(3,dtype="f4"),shape)
        s,c,delta=encode(s,c,self.stats,self.arm,flags)
        ts=lambda x:torch.as_tensor(x,device="cuda",dtype=torch.float32)
        rgb=ts(img[None].copy()).permute(0,3,1,2)/255
        return uint8(self.model(rgb,ts([[0,0]]),ts(maps),ts(s),ts(c),ts(delta)))[0]

if __name__=="__main__":
    from PIL import Image
    from data import read
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb",required=True);p.add_argument("--output",required=True)
    p.add_argument("--arm",choices=list("ABCD"),default="D");p.add_argument("--seed",type=int,default=642501)
    p.add_argument("--center-s",type=float);p.add_argument("--motion");p.add_argument("--wire")
    a=p.parse_args()
    if a.arm!="A" and (a.center_s is None or not a.motion):p.error("B/C/D require --motion and --center-s")
    inference_config()
    sel=read(ROOT/"freeze.json")
    model=Restorer(sel["selected"][a.arm],a.arm,a.seed)
    rec=Recording(a.motion,a.wire,a.arm=="D") if a.arm!="A" else None
    img=np.asarray(Image.open(a.rgb).convert("RGB"))
    Image.fromarray(model.restore(img,rec,a.center_s)).save(a.output)
