"""Working sharp-candidate selector using only camera RGB and packets available at shutter close."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from campaign_models import folder, predict
from choice_cache import ROOT, ANCHOR, SEED
from choice_train import Samples,load
from optical_fusion import OpticalFusion
from pilot_restore import PilotRestorer
from screen import configure, SEEDS
from selection import digest
from sharp_choices import render, CandidateBank, ChoiceRouter
from study_data import ARMS, PREVIOUS, IDENTITY, save_json
from data import read


class WorkingRestorer(PilotRestorer):
    def __init__(self,arm,device="cuda",seed=SEED):
        configure();self.use_p,self.use_c,self.use_s=ARMS[arm]
        self.device=device;self.name="choice_router";self.arm=arm
        norm=PREVIOUS.parent/"go2-deblur-multimodal-20261204/normalization.npz"
        with np.load(norm) as f:self.sm,self.sd,self.cm,self.cd=[f[k].reshape(1,10,-1) for k in ("sm","sd","cm","cd")]
        weights=folder(ANCHOR,"rgb",seed)/"best.pt"
        if seed==SEED:
            record=read(ROOT/"anchor.json")
            anchor_name,expected=record["recipe"],record["sha256"]
        else:
            record=read(ROOT/"replication/registration.json")
            anchor_name,expected=record["anchor"],record["seed_weights"][str(seed)]
        if anchor_name!=ANCHOR or digest(weights)!=expected:raise ValueError("RGB anchor")
        self.base=OpticalFusion(ANCHOR.removeprefix("tile__").split("__")[1])
        self.base.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        self.base.to(device).eval()
        if seed==SEED:
            self.bank=load("candidate_bank","rgb",device);self.router=load("choice_router",arm,device)
        else:
            fits=ROOT/"replication"/str(seed)/"fits"
            self.bank=CandidateBank();self.router=ChoiceRouter()
            for model,role,inputs in ((self.bank,"candidate_bank","rgb"),(self.router,"choice_router",arm)):
                model.load_state_dict(torch.load(fits/f"{role}-{inputs}-{seed}"/"best.pt",weights_only=True,map_location="cpu"))
                model.to(device).eval()

    @torch.inference_mode()
    def process(self,packet):
        x,xy,p,s,c=packet
        ident=torch.as_tensor(IDENTITY,device=x.device).expand_as(p)
        anchor=predict(ANCHOR,self.base,(x,xy,ident,torch.zeros_like(s),torch.zeros_like(c))).clamp(0,1).mul(255).round()/255
        choices=self.bank(x,anchor)
        gate=self.router(x,anchor,choices,xy,p,s,c)
        return anchor,render(choices,gate).clamp(0,1).mul(255).round().byte()

    @torch.inference_mode()
    def __call__(self,rgb,rec=None,center=None):
        _,out=self.process(self.prepare(rgb,rec,center))
        return out[0].permute(1,2,0).cpu().numpy()


@torch.inference_mode()
def replay():
    validation=Samples("validation")
    # Include cold-start packet histories as well as late exposures, plus cache checks on strong frames.
    route_ids=sorted({i for i,j in validation.keys})
    tests=[(route_ids[0],0),(route_ids[0],7),(route_ids[-1],149),validation.keys[0],validation.keys[-1]]
    results=[]
    for arm in ARMS:
        model=WorkingRestorer(arm)
        for i,j in tests:
            route=validation.data.routes[i]
            trajectory=Path(route.r["motion"])
            rec=model.open(trajectory,trajectory.parents[1]/"wire.json")
            packet=model.prepare(route.x[j],rec,(j+.5)/30)
            offline,ref=validation.data.batch([(i,j,0,0)],arm)
            for x,y in zip(packet,offline,strict=True):torch.testing.assert_close(x,y,rtol=0,atol=2.e-5)
            anchor,working=model.process(packet)
            ref_anchor,out=model.process(offline)
            diff=(working.short()-out.short()).abs().max().item()
            if diff>1:raise ValueError((arm,j,diff))
            anchor_diff=None
            if int(route.r["ids"][j]) in validation.ordinal[i]:
                _,cached,_=validation.batch([(i,j,0,0)],arm)
                anchor_diff=int((anchor-cached).abs().max().mul(255).round())
                if anchor_diff>1:raise ValueError((arm,j,"cached anchor",anchor_diff))
            results.append(dict(arm=arm,route=route.r["key"],frame=route.r["ids"][j],max_rgb8_difference=diff,
                                max_anchor_difference=anchor_diff))
        del model
    save_json(ROOT/"packet-replay.json",dict(tests=results))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--motion",type=Path);p.add_argument("--wire",type=Path)
    p.add_argument("--center-s",type=float);p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--seed",type=int,choices=SEEDS,default=SEED)
    a=p.parse_args()
    if a.arm!="rgb" and (a.motion is None or a.center_s is None):p.error("Provide --motion and --center-s for non-RGB inputs")
    model=WorkingRestorer(a.arm,a.device,a.seed)
    img=np.asarray(Image.open(a.image).convert("RGB"))
    Image.fromarray(model(img,model.open(a.motion,a.wire),a.center_s)).save(a.out)
