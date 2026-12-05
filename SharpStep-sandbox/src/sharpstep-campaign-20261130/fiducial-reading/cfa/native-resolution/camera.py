"""Dense Bayer measurements, common photometric stabilization and label-blind visual ROIs."""
from pathlib import Path
import cv2,numpy as np,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from reader import polygon,output,flow,unwrap,decode,MEM
from cheap import Quick

def u8(a):
    return np.rint(a).clip(0,255).astype('u1')


class DenseImage:
    def __init__(self):
        self.prev=None
        self.avg=None
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.flow.setFinestScale(1)
        self.grid=None

    def step(self,raw,dose,binfirst=False):
        if binfirst:
            # One RGGB 2x2 cell supplies R, average of G1,G2, and B.
            r=raw[::2,::2].astype('f4');g=.5*(raw[::2,1::2].astype('f4')+raw[1::2,::2]);b=raw[1::2,1::2]
            gray=(.299*r+.587*g+.114*b-128)*(255./3840)
            factor=.299**2+.5*.587**2+.114**2
        else:
            rgb=cv2.cvtColor(raw,cv2.COLOR_BayerRGGB2RGB)
            gray=(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f4')-128)*(255./3840)
            factor=.28  # Mean squared interpolation/gray weights across RGGB positions.
        a=cv2.blur(gray,(5,5));v=cv2.blur(gray*gray,(5,5))-a*a
        scale=255/dose
        noise=factor*(np.maximum(0,a)*scale+9*scale**2)
        gain=np.maximum(0,1-noise/np.maximum(v,.0001))
        image=u8(a+gain*(gray-a))
        small=cv2.resize(image,(192,108),interpolation=cv2.INTER_AREA)
        if self.prev is None:
            value=image
        else:
            h,w=image.shape
            back=self.flow.calc(small,self.prev,None)
            if self.grid is None:
                yy,xx=np.indices((h,w),dtype='f4');self.grid=np.stack((xx,yy),2)
            coords=self.grid+(w/192)*cv2.resize(back,(w,h),interpolation=cv2.INTER_LINEAR)
            aligned=cv2.remap(self.avg,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            diff=cv2.blur(cv2.absdiff(image,aligned),(3,3)).astype('f4')
            uncertainty=36+noise
            weight=.67*uncertainty/(uncertainty+diff*diff)
            weight*=(coords[:,:,0]>=0)&(coords[:,:,0]<=w-1)&(coords[:,:,1]>=0)&(coords[:,:,1]<=h-1)
            value=u8(image+(aligned.astype('f4')-image)*weight)
        self.prev=small;self.avg=value
        if binfirst:return value,value
        return value,cv2.resize(value,(384,216),interpolation=cv2.INTER_AREA)


def boxes(gray,slot):
    # Three content/search tiles, computed solely on the full low-res image.
    strength=np.abs(cv2.Laplacian(gray,cv2.CV_16S,ksize=3))
    scores=[]
    for i in range(6):
        x=(i%3)*128;y=(i//3)*108
        z=strength[y:y+108:2,x:x+128:2]
        scores.append(float(np.partition(z.ravel(),-64)[-64:].mean()))
    sentinel=slot%6
    order=[sentinel]+[k for k in sorted(range(6),key=lambda j:-scores[j]) if k!=sentinel][:2]
    return [(max(0,i%3*128-8),max(0,i//3*108-8),min(384,(i%3+1)*128+8),
             min(216,(i//3+1)*108+8)) for i in order]


class Read:
    def __init__(self,mode):
        self.mode=mode;self.frame=0;self.old={};self.prev=None;self.roi_log=None
        scale=mode.rsplit('-',1)[-1]
        self.quick=Quick(f'{scale}_2_1')

    def direct(self,gray,dx,dy):
        scale=self.quick.scale
        src=gray if scale==1. else cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        qs,ids,_=self.quick.det.detectMarkers(src)
        if ids is None:return []
        return [(int(i),(polygon(q)+.5)/scale-.5+[dx,dy]) for i,q in zip(ids.ravel(),qs)]

    def step(self,high,low):
        is_high=self.mode.startswith('high');im=high if is_high else low
        ratio=im.shape[1]/384
        tiles=boxes(low,self.frame) if 'roi' in self.mode else [(0,0,384,216)]
        self.roi_log=tiles;found={}
        for tile in tiles:
            x,y,x2,y2=[int(ratio*z) for z in tile]
            for i,q in self.direct(im[y:y2,x:x2],x,y):
                found.setdefault(i,((q+.5)/ratio-.5).astype('f4'))
        objs=[output(i,q,'opencv') for i,q in found.items()]
        now={i:(q,0) for i,q in found.items()}
        for ident,(q,age) in self.old.items():
            if ident in now or age>=2:continue
            nxt=flow(self.prev,low,q)
            if nxt is None:continue
            a=unwrap(low,nxt);b=unwrap(self.prev,q)
            if a is None or b is None:continue
            hit=decode((a+b)*.5,2)
            if hit is None or hit[:2]!=(ident,0) or ((a>.5)!=MEM[ident]).sum()>4:continue
            objs.append(output(ident,nxt,'checked_lk'));now[ident]=(nxt,age+1)
        self.prev=low;self.old=now;self.frame+=1
        return objs
