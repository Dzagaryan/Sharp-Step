"""Same calibrated mixture decision, with full-image search deferred until reacquisition is needed."""
from pathlib import Path
import sys
import cv2
import numpy as np

MIX=Path(__file__).resolve().parents[1]/"north-star-visual-stop-mixture-v1"
sys.path.insert(0,str(MIX))
from mixture import MixtureDetector,detect,labels


class FastMixtureDetector(MixtureDetector):
    def acquire(self,rgb):
        return self.initialize_green(rgb,detect(rgb))

    def __call__(self,rgb):
        if self.track is None:
            return self.acquire(rgb)
        x,y,last=self.track;h,w=last.shape
        l,t=max(x-8,0),max(y-8,0);right,bottom=min(rgb.shape[1],x+w+8),min(rgb.shape[0],y+h+8)
        crop=rgb[t:bottom,l:right]
        r,g,b=crop.astype("i2").transpose(2,0,1)
        a=r-b;z=g-b;chroma=a+z
        ct,ids,stats=labels((chroma>=80)&(a>=-20)&(z>=-20))
        prev=ids[y-t:y-t+h,x-l:x-l+w][last]
        overlap=np.bincount(prev,minlength=ct)
        old_area=int(last.sum())
        chosen=None
        for k in range(1,ct):
            area=int(stats[k,cv2.CC_STAT_AREA]);intersect=int(overlap[k])
            if area>=64 and intersect>=max(64,.5*min(old_area,area)) and .4*old_area<=area<=2.5*old_area:
                if chosen is None or intersect>chosen[0]:chosen=(intersect,k)
        if chosen is None:
            self.track=None
            return self.acquire(rgb)
        k=chosen[1];x0,y0,w0,h0,area=map(int,stats[k]);obj=ids==k
        interior=cv2.erode(obj.astype("u1"),np.ones((3,3),np.uint8)).astype(bool)
        if interior.sum()<64:interior=obj
        fraction=float(np.median(a[interior]/chroma[interior]))
        supported=np.where(obj[:,:,None],crop,np.uint8(0))
        local=detect(supported)
        label="stop" if fraction>=.125 or local["decision"]=="stop" else ("go" if local["decision"]=="go" else "unknown")
        self.track=(l+x0,t+y0,obj[y0:y0+h0,x0:x0+w0].copy())
        return self.result(label,local,fraction,area)
