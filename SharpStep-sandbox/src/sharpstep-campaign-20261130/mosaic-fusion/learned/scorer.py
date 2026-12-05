"""Causal Bayer-burst inference; target geometry and sharp images are never inputs."""
from pathlib import Path
import sys
import cv2,numpy as np,torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent;BASE=PARENT.parent
sys.path.insert(0,str(PARENT));from fuse import estimate,warp,inside,GRID,MASK
from cfa import primary,to8
from fast import FastRestore,History
def sensor8(raw):
    a=np.asarray(raw)
    if a.dtype==np.uint16:return to8((a.astype('f4')-128)*(255./3840))
    if a.dtype!=np.uint8:raise ValueError('Expected uint8 RGGB or uint16 DN with black=128 and white=3968.')
    return a
class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Conv2d(28*4+2,24,1)
        self.local=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(24,24,3,groups=3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(24,24,1))
        self.output=nn.Conv2d(24,12,1)
        nn.init.normal_(self.output.weight,std=.001);nn.init.zeros_(self.output.bias)
    def forward(self,features,level):
        x=features/255.;z=F.pixel_unshuffle(x-.5,2)
        lev=torch.cat((torch.log2(level[:,:1]/200)/3,(level[:,1:2]-12)/8),1)[:,:,None,None]
        h=F.leaky_relu(self.entry(torch.cat((z,lev.expand(-1,-1,*z.shape[-2:])),1)),.1)
        return x[:,:3]+F.pixel_shuffle(self.output(h+self.local(h)),2)
def frozen_base():
    m=FastRestore().eval().to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(BASE/'cfa-restoration/weights/cfa/step-4000.pt',map_location='cpu',weights_only=True));return m
@torch.inference_mode()
def base_output(model,feat,l,ms):
    x=torch.from_numpy(feat[None]).permute(0,3,1,2).float();x=torch.cat((x,torch.full_like(x[:,:2],128.)),1).contiguous(memory_format=torch.channels_last)
    lev=torch.tensor([[l,ms]],dtype=torch.float32);p=model(x,lev,'video')
    return p[0].mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
class Inputs:
    def __init__(self,model):
        self.model=model;self.reset()
    def reset(self):
        self.base_history=History();self.prev=[];self.back=[];self.forward=[]
    def update(self,raw,light,ms):
        # CCD lattice phases are fixed in the native image domain, before any warp or crop.
        raw=sensor8(raw);assert raw.shape==(216,384)
        _,direct,guide=primary(raw,light,ms);gray=cv2.cvtColor(guide,cv2.COLOR_RGB2GRAY)
        base_feat=np.concatenate((direct,guide,self.base_history.update(guide,light*ms/8)),2)
        base=base_output(self.model,base_feat,light,ms)
        if self.prev:
            b=estimate(gray,self.prev[0]['gray'],None);f=estimate(self.prev[0]['gray'],gray,None)
            back=[b]+[b+warp(old-GRID,b) for old in self.back[:2]]
            forward=[f]+[old+warp(f-GRID,old) for old in self.forward[:2]]
        else:back=[];forward=[]
        sigma=255*np.sqrt(np.maximum(guide.mean(2)/255,0)/(light*ms/8)+9/(light*ms/8)**2)
        covs=[];samples=[];rgb=[]
        for i in range(3):
            if i>=len(self.prev):
                covs.append(np.zeros((*raw.shape,4),'u1'));samples.append(np.zeros_like(base));rgb.append(np.zeros_like(base));continue
            k=self.prev[i];m=back[i];f=forward[i]
            coverage=warp(MASK,m)
            numerator=warp(k['sparse'],m)
            val=numerator/np.maximum(coverage,1e-8)
            fb=np.linalg.norm(m+warp(f-GRID,m)-GRID,axis=2)
            diff=cv2.blur(cv2.absdiff(guide,warp(k['guide'],m)).mean(2).astype('f4'),(5,5))
            conf=np.exp(-.5*((diff/(4+1.5*sigma))**2+(fb/1.5)**2))*inside(m)
            covs.append(to8(255*np.concatenate((coverage,conf[...,None]),2)))
            samples.append(to8(val));rgb.append(warp(k['direct'],m))
        self.prev=([dict(gray=gray,direct=direct,guide=guide,sparse=raw[...,None]*MASK)]+self.prev)[:3]
        self.back,self.forward=back,forward
        return np.concatenate([base,raw[...,None],direct,*covs],2),np.concatenate(samples,2),np.concatenate(rgb,2)
class BurstScorer:
    def __init__(self,threads=1,weights=None):
        torch.set_num_threads(threads);cv2.setNumThreads(threads)
        self.inputs=Inputs(frozen_base());self.nets={};self.folder=Path(weights) if weights else HERE/'models';self.reset()
    def reset(self):
        self.inputs.reset();self.last_settings=None
    def _net(self,arm):
        if arm not in self.nets:
            m=Residual().eval().to(memory_format=torch.channels_last)
            m.load_state_dict(torch.load(self.folder/(arm+'.pt'),map_location='cpu',weights_only=True));self.nets[arm]=m
        return self.nets[arm]
    @torch.inference_mode()
    def update(self,raw,light,ms,methods=('raw','rgb','raw_on_rgb','base')):
        if self.last_settings is not None and (light,ms)!=self.last_settings:raise ValueError('Reset at a change of exposure series.')
        self.last_settings=(light,ms);common,v,w=self.inputs.update(raw,light,ms);out={};level=torch.tensor([[light,ms]],dtype=torch.float32)
        for tag in methods:
            if tag=='base':out[tag]=common[:,:,:3].copy();continue
            if tag not in ('raw','rgb','raw_on_rgb','rgb_on_raw','raw_no_history','rgb_no_history'):raise ValueError(tag)
            arm=tag.split('_')[0];source=w if tag in ('rgb','raw_on_rgb') else v;info=common
            if tag.endswith('no_history'):
                source=np.zeros_like(v);info=common.copy();info[:,:,7:]=0
            x=torch.from_numpy(np.concatenate((info,source),2)[None]).permute(0,3,1,2).float().contiguous(memory_format=torch.channels_last)
            pred=self._net(arm)(x,level)[0];out[tag]=pred.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
        return out
    def predict_sequence(self,raw,light,ms,methods=('raw','rgb','raw_on_rgb','base')):
        self.reset();seq=[self.update(a,light,ms,methods) for a in raw]
        if not seq:raise ValueError('At least one RGGB observation is required.')
        return {k:np.stack([v[k] for v in seq]) for k in methods}
