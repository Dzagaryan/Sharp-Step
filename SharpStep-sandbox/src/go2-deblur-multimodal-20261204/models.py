"""Pretrained RGB/gyro backbones and geometry-conditioned Go2 restorers."""
import ast
import sys
import types
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from data import HERE,RUNS,FAST,get_module

def author_naf():
    root=HERE/"author/nafnet"
    # Import exactly the two required normalisation classes without importing BasicSR's training stack.
    nodes=ast.parse((root/"arch_util.py").read_text()).body
    context={"torch":torch,"nn":nn}
    exec(compile(ast.Module([n for n in nodes if getattr(n,"name","") in ("LayerNormFunction","LayerNorm2d")],[]),str(root/"arch_util.py"),"exec"),context)
    loc=get_module("naf_local_pool",root/"local_arch.py")
    m=types.ModuleType("naf_author");m.__dict__.update(LayerNorm2d=context["LayerNorm2d"],Local_Base=loc.Local_Base)
    code=ast.parse((root/"NAFNet_arch.py").read_text())
    code.body=[n for n in code.body if not (isinstance(n,ast.ImportFrom) and (n.module or "").startswith("basicsr."))]
    exec(compile(code,str(root/"NAFNet_arch.py"),"exec"),m.__dict__)
    net=m.NAFNetLocal(width=64,enc_blk_nums=[1,1,1,28],middle_blk_num=1,dec_blk_nums=[1,1,1,1])
    pack=torch.load(root/"NAFNet-GoPro-width64.pth",map_location="cpu",weights_only=True)
    net.load_state_dict(pack["params"] if "params" in pack else pack,strict=True)
    return net

def get_backbone(name):
    if name=="naf":return author_naf()
    if name=="blind":
        sys.path.insert(0,str(RUNS.parent))
        pub=RUNS/"go2-published-baselines.uqFOEQkd"
        return get_module("author_deepblind",pub/"published.py").DeepGyro(pub/"DeepBlind.hdf5")
    if name=="gyro":
        folder=FAST.parent/"modern-baseline";util=get_module("gyro_author_ops",folder/"upstream/arch_util.py")
        src=(folder/"upstream/model.py").read_text().replace("from arch_util import","from gyro_author_ops import")
        sys.modules["gyro_author_ops"]=util
        m=types.ModuleType("gyro_author_net");exec(compile(src,str(folder/"upstream/model.py"),"exec"),m.__dict__)
        net=m.GyroDeblurNet(img_channel=3,width=32,enc_blk_nums=[2,2,2],middle_blk_num=16,dec_blk_nums=[1,1,1])
        net.load_state_dict(torch.load(folder/"ckpt_gyroblur_synth_epoch_300.pt",map_location="cpu",weights_only=True))
        return net
    raise KeyError(name)

def field(maps,xy,h,w,stride=1):
    """Eight time-ordered pixel displacements for each crop coordinate."""
    b=len(xy);dev=maps.device
    yy,xx=torch.meshgrid(torch.arange(0,h,stride,device=dev),torch.arange(0,w,stride,device=dev),indexing="ij")
    pixels=torch.stack((xx[None]+xy[:,0,None,None],yy[None]+xy[:,1,None,None],torch.ones_like(xx).expand(b,-1,-1)),1).float()
    # Do homogeneous projection in fp32 even during a mixed-precision backbone pass.
    with torch.autocast(device_type=dev.type,enabled=False):
        uv=torch.einsum("bnij,bjhw->bnihw",maps.float(),pixels)
        uv=uv[:,:,:2]/uv[:,:,2:3].clamp_min(.10)
        inc=uv[:,1:]-uv[:,:-1]
    return inc.flatten(1,2)

def latent_encoder(n,out):
    return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,out))

class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1))
    def forward(self,x):return x+self.layers(x)*.25

class ScaleNet(nn.Module):
    def __init__(self,channels,width):
        super().__init__()
        self.top=nn.Sequential(nn.Conv2d(channels,width,3,padding=1),Block(width),Block(width))
        self.low=nn.Sequential(nn.Conv2d(width,2*width,4,stride=2,padding=1),Block(2*width),Block(2*width))
        self.mid=nn.Sequential(nn.Conv2d(2*width,3*width,4,stride=2,padding=1),Block(3*width),Block(3*width),
                               nn.Conv2d(3*width,2*width,3,padding=1))
        self.up=nn.Sequential(Block(2*width),nn.Conv2d(2*width,width,3,padding=1))
        self.final=nn.Sequential(Block(width),nn.Conv2d(width,3,3,padding=1))
        nn.init.zeros_(self.final[-1].weight);nn.init.zeros_(self.final[-1].bias)
    def forward(self,x):
        top=self.top(x);low=self.low(top)
        coarse=F.interpolate(self.mid(low),size=low.shape[2:],mode="bilinear",align_corners=False)
        return self.final(top+F.interpolate(self.up(low+coarse),size=top.shape[2:],mode="bilinear",align_corners=False))

def inverse_hint(img,offset):
    b,_,h,w=img.shape
    inc=offset.reshape(b,8,2,h,w)
    pos=F.pad(inc.cumsum(1),(0,0,0,0,0,0,1,0));pos=pos-pos[:,4:5]
    yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=img.device),torch.linspace(-1,1,w,device=img.device),indexing="ij")
    origin=torch.stack((xx,yy),-1)
    scale=img.new_tensor([2/(w-1),2/(h-1)])
    grid=origin+pos.permute(0,1,3,4,2)*scale
    # Residual from one local forward-blur operation yields a stable inverse-filter cue.
    samples=F.grid_sample(img[:,None].expand(-1,9,-1,-1,-1).reshape(-1,3,h,w),grid.reshape(-1,h,w,2),padding_mode="border",align_corners=True)
    return img-samples.reshape(b,9,3,h,w).mean(1)

class Restoration(nn.Module):
    def __init__(self,kind,arm,ns,nc,width=32):
        super().__init__();self.kind=kind;self.arm=arm
        external=kind in ("blind","naf","gyro")
        self.base=get_backbone(kind) if external else None
        self.sens=latent_encoder(ns,8) if arm>=3 else None
        self.cmd=latent_encoder(nc,8) if arm==4 else None
        self.end=kind.startswith("end")
        if kind=="wiener":
            from physics_model import WienerHint
            self.inverse=WienerHint()
        if self.end and kind=="end_aux":self.aux=nn.Linear(16,30)
        self.scales=ScaleNet(3+3+(19 if arm>=2 and not self.end else 0)+(8 if arm>=3 else 0)+(8 if arm==4 else 0),width)
    def original(self,img,gyro):
        if self.kind=="gyro":return self.base(img,gyro,gyro,100)
        if self.kind=="naf":
            # Official GoPro network works in display-encoded RGB; restore the linear metric scale.
            srgb=torch.where(img<=.0031308,12.92*img,1.055*img.clamp_min(.0031308).pow(1/2.4)-.055)
            y=self.base(srgb).clamp(0,1)
            return torch.where(y<=.04045,y/12.92,((y+.055)/1.055).pow(2.4))
        return self.base(img)
    def forward(self,img,xy,path,gyromap,s,c):
        h,w=img.shape[-2:];guide=None;aux=None
        if self.arm>=2 and not self.end:guide=field(path,xy,h,w)
        if self.base is not None:
            native=None
            if self.kind=="gyro":
                if self.arm==1:native=img.new_zeros(len(img),16,h//2,w//2)
                elif self.arm==2:native=guide[:,:,::2,::2]
                else:native=field(gyromap,xy,h,w,2)
            start=self.original(img,native)
        else:start=img
        features=[img,start]
        if guide is not None:
            hint=self.inverse(img,guide) if hasattr(self,"inverse") else inverse_hint(img,guide)
            features.extend([guide.clamp(-20,20)/4,hint])
        codes=[]
        if self.sens is not None:codes.append(self.sens(s))
        if self.cmd is not None:codes.append(self.cmd(c))
        if codes:
            code=torch.cat(codes,1);features.append(code[:,:,None,None].expand(-1,-1,h,w))
            if hasattr(self,"aux"):aux=self.aux(code)
        return start+self.scales(torch.cat(features,1)),aux
