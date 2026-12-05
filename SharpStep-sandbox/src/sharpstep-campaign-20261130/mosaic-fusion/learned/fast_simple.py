"""Incremental form of the preselected four-frame detail_planes comparator."""
from scorer import *
from cfa import mhc,filter_planes
import evaluate_bank as ev
FILT=ev.build.__globals__
class Detail:
    def __init__(self):self.maps=[];self.conf=[];self.history=[]
    def update(self,raw,light,ms):
        dose=light*ms/8;cur=to8(mhc(filter_planes(raw,light,ms)));gray=cv2.cvtColor(cur,cv2.COLOR_RGB2GRAY)
        if not self.history:out=cur
        else:
            prev,oldgray=self.history[0];dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            b=dis.calc(gray,oldgray,None);coords=GRID+b;f=dis.calc(oldgray,gray,None)
            rel=np.exp(-.5*(np.linalg.norm(b+warp(f,coords),axis=2)/1.25)**2)*inside(coords)
            maps=[coords]+[coords+warp(m-GRID,coords) for m in self.maps[:2]];con=[rel]+[rel*warp(c,coords) for c in self.conf[:2]]
            total=cur.astype('f4');weight=np.ones(cur.shape[:2],'f4')
            for (pr,_),m,c in zip(self.history,maps,con):
                val,w=FILT['normalized'](cur,pr,m,c,dose);total+=w[...,None]*val;weight+=w
            hi=cur.astype('f4')-cv2.GaussianBlur(cur.astype('f4'),(0,0),.85)
            out=to8(total/weight[...,None]+.3*(1-1/weight[...,None])*hi)
            self.maps,self.conf=maps,con
        self.history=([(cur,gray)]+self.history)[:3];return ev.previous.restore_color(out)
