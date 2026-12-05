"""Full-resolution GS20 acceleration. The tile selector consumes only delivered inputs."""
from pathlib import Path
import pickle
import sys
import time

import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'runs/gs20-estimated-motion-training-v1'),str(ROOT/'control_gs')]
from restore_selective import SelectiveRestorer,mean_rgb_change
from study import cal,ex
from photon_restore import filter_rgb

H,W,K=216,384,32
XY=np.array([(x,y) for y in range(0,H,K) for x in range(0,W,K)])
CENTERS=XY+(K-1)/2
GRID=np.arange(H*W).reshape(H,W)
PAD=np.pad(GRID,((8,16),(8,8)),mode='reflect')
IX=np.stack([PAD[y:y+48,x:x+48] for x,y in XY])
MID=IX[:,8:-8,8:-8]
INDEX=np.arange(len(XY))
NOISE=torch.full((len(XY),1,1),.02)

def aggregate(field):
    return cv2.resize(cv2.copyMakeBorder(field,0,8,0,0,cv2.BORDER_REFLECT_101),(12,7),interpolation=cv2.INTER_AREA).ravel()

def features(raw,previous,base,tr):
    gray=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY).astype('f4')
    delta=cv2.absdiff(gray,cv2.cvtColor(previous,cv2.COLOR_RGB2GRAY).astype('f4'))
    residual=cv2.absdiff(gray,cv2.cvtColor(base,cv2.COLOR_RGB2GRAY).astype('f4'))
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=.125)
    dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,scale=.125)
    contrast=aggregate(gray**2)-aggregate(gray)**2
    trajectory=tr[:,-1]-tr[:,0]
    gx,gy,gxy=map(aggregate,(dx*dx,dy*dy,dx*dy))
    projected=gx*trajectory[:,0]**2+gy*trajectory[:,1]**2+2*gxy*trajectory.prod(axis=1)
    return np.column_stack([trajectory,tr.std(axis=1),tr.mean(axis=1),np.linalg.norm(tr.max(1)-tr.min(1),axis=1),
             aggregate(gray),contrast,gx,gy,gxy,projected,aggregate(delta),aggregate(delta**2),aggregate(residual),
             aggregate(np.abs(cv2.Laplacian(gray,cv2.CV_32F))),CENTERS])

def core_predict(net,reg,raw,base,tr,ids,halo=False,timers=None):
    def stamp(name):
        if timers is not None:
            timers.append((name,time.perf_counter_ns()))
    stamp("start")
    sel=ids
    tiles=np.take(raw.reshape(-1,3),IX[sel],axis=0)
    baseline=np.take(base.reshape(-1,3),MID[sel],axis=0).astype('f4')
    rgb=ex.inputs(tiles)
    field=torch.from_numpy(np.ascontiguousarray(tr[sel]))
    noise=NOISE[:len(sel)]
    stamp("gather")
    with torch.inference_mode():
        if not halo:
            restored=net(rgb,field,noise)[:,:,8:-8,8:-8]
        else:
            n,_,h,w=rgb.shape
            low=field.floor().long()
            part=field-low
            kernel=rgb.new_zeros(n,h*w)
            for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
                x=(low[:,:,0]+dx)%w
                y=(low[:,:,1]+dy)%h
                weights=(part[:,:,0] if dx else 1-part[:,:,0])*(part[:,:,1] if dy else 1-part[:,:,1])
                kernel.scatter_add_(1,y*w+x,weights/field.shape[1])
            otf=torch.fft.rfft2(kernel.view(n,h,w))
            regval=.04+15*noise.square()
            gain=otf.conj()*(1+regval)/(otf.abs().square()+regval)
            inv=torch.fft.irfft2(torch.fft.rfft2(rgb)*gain[:,None],s=(h,w))
            dd=(inv-rgb).clamp(-.6,.6)[:,:,3:-3,3:-3]
            crop=rgb[:,:,3:-3,3:-3]
            scale=field.square().sum(-1).mean(1).sqrt().view(n,1,1,1)/5
            inp=torch.cat([crop-.5,dd,scale.expand(n,1,h-6,w-6),noise[:,None].expand(n,1,h-6,w-6)*20],1)
            stamp("fft")
            # Convolution receptive radius 1+1+2+1 = 5, so the retained center sees identical RGB context.
            residual=net.layers(inp.contiguous(memory_format=torch.channels_last))
            stamp("cnn")
            restored=(crop+.5*dd+residual)[:,:,5:-5,5:-5]
        out=(restored.clamp(0,1).permute(0,2,3,1).numpy()*255)
    stamp("propose")
    d=out-baseline
    inputs=cal.characteristics(baseline,d,tr[sel],True)
    stamp("features")
    strength=reg.predict(inputs).clip(0,1)
    stamp("calibrate")
    patches=(baseline+strength[:,None,None,None]*d).round().clip(0,255).astype('u1')
    stamp("pack")
    return patches

def add_patches(base,ids,patches):
    if len(ids)==84 and np.array_equal(ids,INDEX):
        return patches.reshape(7,12,32,32,3).transpose(0,2,1,3,4).reshape(224,W,3)[:H]
    out=base.copy()
    for k,p in zip(ids,patches):
        x,y=XY[k]; height=min(K,H-y)
        out[y:y+height,x:x+K]=p[:height]
    return out

class Fast:
    def __init__(self):
        self.core=SelectiveRestorer()
        self.net=self.core.net.to(memory_format=torch.channels_last)
        self.reg=self.core.reg
        self.selector=None

    def load_selector(self):
        with (HERE/'selector.pkl').open('rb') as f:
            self.selector=pickle.load(f)

    def apply(self,raw,previous,pose,budget,halo=True):
        base=filter_rgb(raw,1000,20)
        if previous is None or mean_rgb_change(raw,previous)<=4:
            return base,0
        tr=ex.paths(pose,CENTERS)
        if budget<84:
            gain=self.selector.predict(features(raw,previous,base,tr))
            ids=np.flatnonzero(gain>0)
            ids=ids[np.argsort(-gain[ids],kind='stable')[:budget]]
            if not len(ids):
                return base,0
        else:
            ids=INDEX
        patches=core_predict(self.net,self.reg,raw,base,tr,ids,halo=halo)
        return add_patches(base,ids,patches),len(ids)
