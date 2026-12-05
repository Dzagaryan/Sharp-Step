"""Geometry consumes only emitted rectified uint8 gray observations and optional past stereo buffer."""
from pathlib import Path
import sys,cv2
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'physical-streaming-pose'))
from portable_pose import Layer

class GrayPose:
    def __init__(self,mode,rig):
        self.mode=mode;self.rig=rig;self.i=-1;self.raw=Layer(rig,True,mode=='light')
        self.backup=None;self.buffer=[];self.hist=cv2.createCLAHE(2.,(8,8));self.trigger=None
    def run_chain(self,frames):
        layer=Layer(self.rig,False,True)
        for j,(a,b) in enumerate(frames):layer.push(j,a,b)
        return layer
    def finish_post(self,load_rights):
        enhanced=[(self.hist.apply(a),None if b is None else self.hist.apply(b)) for a,b in self.buffer]
        full=Layer(self.rig,True,False)
        for j,(a,b) in enumerate(enhanced):full.push(j,a,b)
        q=full.whole()
        if q is not None:return q,'clahe-whole'
        if load_rights is not None:
            for j,b in load_rights().items():
                self.buffer[j]=(self.buffer[j][0],b)
                enhanced[j]=(enhanced[j][0],self.hist.apply(b))
        q=self.run_chain(enhanced).product
        if q is not None:return q,'clahe-chain'
        q=self.run_chain(self.buffer).product
        return (q,'raw-chain') if q is not None else (None,'fail')
    def push(self,a,b,load_rights=None):
        self.i+=1;i=self.i;self.raw.push(i,a,b)
        if self.mode in ('post-ready','post-buffer','demand'):self.buffer.append((a,b))
        if self.mode=='demand':
            if self.backup:self.backup.push(i,a,b)
            elif all(len(x[1])<12 for x in self.raw.full):
                self.trigger=i;self.backup=self.run_chain(self.buffer)
        if i<36:return
        q=self.raw.whole()
        if q is not None:return q,'raw'
        if self.mode=='raw':return None,'fail'
        if self.mode in ('post-ready','post-buffer'):return self.finish_post(load_rights)
        if self.mode=='demand' and self.backup is None:
            self.trigger=36;self.backup=self.run_chain(self.buffer)
        q=self.backup.product if self.mode=='demand' else self.raw.product
        return (q,'raw-chain') if q is not None else (None,'fail')
