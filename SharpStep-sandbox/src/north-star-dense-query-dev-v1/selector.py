"""Dense, causal RGB texture-patch assignment at a bounded change in look direction."""
from pathlib import Path
import importlib.util
import cv2
import numpy as np

S=Path(__file__).resolve().parents[1]/'north-star-rgb-point-assignment-dev-v1/selector.py'
spec=importlib.util.spec_from_file_location('_source_aim_cone',S)
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)

def pixels(rgb,gray):
    """The motor's original ROI and aim cone; the pool itself has no corner threshold."""
    old=source.choose_rule(rgb,gray,'B')
    if old is None:return np.empty((0,2),'f4'),old
    achromatic=cv2.erode((np.ptp(rgb,axis=2)<=28).astype('u1'),np.ones((9,9),'u1'))
    y,x=np.where(achromatic[55:160,142:326]>0)
    xy=np.column_stack((x+142,y+55)).astype('f4')
    a=source.angles(xy);b=source.angles(old);nom=source.angles(source.DESIRED)
    valid=(abs(a[:,0]-b[0])<=1)&(abs(a[:,1]-b[1])<=4)
    valid &= (abs(a[:,0]-nom[0])<=abs(b[0]-nom[0])+1)&(abs(a[:,1]-nom[1])<=max(4.5,abs(b[1]-nom[1])))
    return xy[valid],old

def score(gray,xy):
    """Strength throughout the template, balanced in both gradient directions."""
    eigen=cv2.cornerMinEigenVal(gray,5,ksize=3)
    block=cv2.boxFilter(eigen,cv2.CV_32F,(11,11))
    center=cv2.boxFilter(eigen,cv2.CV_32F,(5,5))
    gradx=cv2.Sobel(gray,cv2.CV_32F,1,0);grady=cv2.Sobel(gray,cv2.CV_32F,0,1)
    box=lambda x:cv2.boxFilter(x,cv2.CV_32F,(15,15))
    xx,yy,xygrad=box(gradx*gradx),box(grady*grady),box(gradx*grady)
    trace=xx+yy
    balanced=np.clip(4*(xx*yy-xygrad**2)/(trace*trace+1e-8),0,1)
    u,v=xy.astype(int).T
    quarters=np.stack([block[v+j,u+i] for j in (-5,5) for i in (-5,5)])
    return np.sqrt(np.maximum(0,quarters.min(axis=0))*np.maximum(0,center[v,u]))*(.15+.85*balanced[v,u])

def choose(rgb,gray):
    xy,_=pixels(rgb,gray)
    if not len(xy):return None
    return xy[source.key_rank(xy,score(gray,xy))].copy()
