"""Causal single-frame assignment. Output a single float32 (u,v) query or None."""
from pathlib import Path
import json
import cv2
import numpy as np

FOCUS=220.8
CENTER=np.array([191.5,107.5])
DESIRED=np.array([238.3,107.5])

def angles(xy):
    xy=np.asarray(xy,dtype=np.float64)
    dx,dy=np.moveaxis((xy-CENTER)/FOCUS,-1,0)
    return np.stack((np.degrees(np.arctan(dx)),np.degrees(np.arctan2(dy,np.sqrt(1+dx*dx)))),axis=-1)

def key_rank(xy,score):
    distance=((xy-DESIRED)**2).sum(axis=1)
    return int(np.lexsort((xy[:,0],xy[:,1],distance,-np.asarray(score)))[0])

def candidate_pool(rgb,gray):
    if gray.ndim!=2 or gray.shape!=(216,384) or rgb.shape!=(*gray.shape,3):
        raise ValueError('expected aligned 384×216 RGB/gray')
    chroma=np.ptp(rgb,axis=2)
    neutral=cv2.erode((chroma<=28).astype('u1'),np.ones((9,9),'u1'))
    mask=np.zeros_like(gray);mask[55:160,142:326]=255*neutral[55:160,142:326]
    coarse=cv2.goodFeaturesToTrack(gray,80,.045,6,mask=mask,blockSize=5)
    if coarse is None:return np.empty((0,2),'f4'),None
    coarse=coarse[:,0].copy();anchor=coarse[key_rank(coarse,np.zeros(len(coarse)))]
    dense=cv2.goodFeaturesToTrack(gray,0,.045,3,mask=mask,blockSize=5)
    candidates=np.unique(np.concatenate((coarse,dense[:,0]),axis=0),axis=0)
    ar=angles(anchor);ac=angles(candidates);desired=angles(DESIRED)
    keep=(abs(ac[:,0]-ar[0])<=1)&(abs(ac[:,1]-ar[1])<=4)
    keep &= abs(ac[:,0]-desired[0])<=abs(ar[0]-desired[0])+1
    keep &= abs(ac[:,1]-desired[1])<=max(4.5,abs(ar[1]-desired[1]))
    candidates=candidates[keep]
    return candidates,int(np.flatnonzero((candidates==anchor).all(axis=1))[0])

def texture(gray,xy):
    strength=cv2.cornerMinEigenVal(gray,5,ksize=3)
    result=[]
    for u,v in xy.astype(int):
        quadrants=[strength[v+y:v+y+11,u+x:u+x+11].mean() for x in (-10,0) for y in (-10,0)]
        middle=float(strength[v-3:v+4,u-3:u+4].mean())
        result.append(np.sqrt(max(0,min(quadrants))*max(0,middle)))
    q=np.asarray(result)
    return q/max(1e-12,float(q.max()))

def uniqueness(gray,xy):
    out=[]
    for u,v in xy.astype(int):
        image=gray[v-19:v+20,u-19:u+20]
        template=gray[v-7:v+8,u-7:u+8]
        corr=cv2.matchTemplate(image,template,cv2.TM_CCOEFF_NORMED)
        corr[9:16,9:16]=-1
        out.append(max(0.,1-float(corr.max())))
    return np.asarray(out)

def self_test(gray,xy):
    # Global transforms are synthetically applied only to this already arrived first frame.
    # Their exact images and coordinates are known without camera or scene motion.
    loss=np.zeros(len(xy))
    for theta,scale,dx,dy in [(-2,.99,.51,-.77),(2,1.01,-.51,.77),(1,1.025,.63,.46),(-1,.975,-.63,-.46)]:
        M=cv2.getRotationMatrix2D(tuple(DESIRED),theta,scale);M[:,2]+=[dx,dy]
        warped=cv2.warpAffine(gray,M,(gray.shape[1],gray.shape[0]),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        predicted,ok,_=cv2.calcOpticalFlowPyrLK(gray,warped,xy[:,None].copy(),None,winSize=(15,15),maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,24,.002))
        expect=xy@M[:,:2].T+M[:,2]
        loss+=np.where(ok.ravel(),np.minimum(2,np.linalg.norm(predicted[:,0]-expect,axis=1)),2.)
    return loss/4

def analyze(rgb,gray,modes=('B','N','Q','U','T')):
    xy,old=candidate_pool(rgb,gray)
    if old is None:return xy,{name:None for name in modes}
    scores={'B':int(old),'N':key_rank(xy,np.zeros(len(xy)))}
    if any(name in modes for name in ('Q','U','T')):
        q=texture(gray,xy);scores['Q']=key_rank(xy,q)
        if 'U' in modes:scores['U']=key_rank(xy,q*(.20+uniqueness(gray,xy)))
        if 'T' in modes:scores['T']=key_rank(xy,q/(.05+self_test(gray,xy)))
    return xy,{name:scores[name] for name in modes}

def choose_rule(rgb,gray,method):
    xy,idx=analyze(rgb,gray,(method,))
    return None if idx[method] is None else xy[idx[method]].copy()

# Import is inexpensive. The winning method (or rejected descriptive candidate) is read once,
# before any live frames. An approved deployment is additionally identified by deploy.json.
_CONFIG=Path(__file__).with_name('selection.json')
_METHOD=json.loads(_CONFIG.read_text())['method'] if _CONFIG.exists() else None
def choose(rgb,gray):
    if _METHOD is None:raise RuntimeError('assignment has not been selected on its development split')
    return choose_rule(rgb,gray,_METHOD)
