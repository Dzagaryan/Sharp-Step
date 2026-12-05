"""Frame-local OpenCV 4.11 ArUco and an independent causal quadrilateral/bit-consensus reader."""
import cv2,numpy as np
from collections import deque
DICT=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11);assert DICT.maxCorrectionBits==0
MEM=np.stack([cv2.aruco.generateImageMarker(DICT,i,8)[1:7,1:7]>127 for i in range(len(DICT.bytesList))])
BOOK=np.ascontiguousarray(np.packbits(np.concatenate([np.rot90(MEM,k,axes=(1,2)) for k in range(4)]).reshape(-1,36),axis=1));N=len(MEM)
TEMPLATE=np.array([[4.5,4.5],[44.5,4.5],[44.5,44.5],[4.5,44.5]],'f4')
LK=dict(winSize=(17,17),maxLevel=2,criteria=(3,22,.03))
QPOSE=np.float32([[0,0],[1,0],[1,1],[0,1],[.5,.5],[.25,.25],[.75,.25],[.75,.75],[.25,.75]])
def polygon(c):return np.array(c,dtype='f4').reshape(4,2)
def side(q):return np.mean(np.linalg.norm(q-np.roll(q,1,axis=0),axis=1))
def unwrap(gray,q):
 h=cv2.getPerspectiveTransform(TEMPLATE,q);pic=cv2.warpPerspective(gray,h,(50,50),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
 vals=pic.reshape(10,5,10,5)[:,1:4,:,1:4].mean((1,3));quiet=np.r_[vals[0],vals[-1],vals[1:-1,0],vals[1:-1,-1]];outer=vals[1:9,1:9]
 frame=np.r_[outer[0],outer[-1],outer[1:-1,0],outer[1:-1,-1]];dark=np.median(frame);white=np.median(quiet);span=white-dark
 if span<8:return None
 norm=(vals-dark)/span
 if (quiet>dark+.45*span).mean()<.70 or (frame<dark+.55*span).mean()<.76:return None
 return norm[2:8,2:8].clip(-.5,1.5)
def decode(a,radius,margin=3):
 obs=np.ascontiguousarray(np.packbits((a>.5).reshape(1,-1),axis=1));d,idx=cv2.batchDistance(obs,BOOK,cv2.CV_32S,normType=cv2.NORM_HAMMING,K=2)
 if d[0,0]>radius or d[0,1]-d[0,0]<margin:return None
 k=int(idx[0,0]);return k%N,k//N,int(d[0,0])
def flow(a,b,q):
 h=cv2.getPerspectiveTransform(QPOSE[:4],q);p=cv2.perspectiveTransform(QPOSE[None],h)[0]
 xy,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p[:,None],None,**LK);back,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,xy,None,**LK)
 t=(ok.ravel()&ok2.ravel()).astype(bool)&(np.linalg.norm(back[:,0]-p,axis=1)<.9)
 if t.sum()<6:return None
 H,_=cv2.findHomography(p[t],xy[t,0],0)
 if H is None:return None
 v=cv2.perspectiveTransform(q[None],H)[0]
 if not np.isfinite(v).all() or np.max(np.linalg.norm(v-q,axis=1))>32 or not cv2.isContourConvex(v) or not(.75<side(v)/side(q)<1.32):return None
 return v
def output(id,q,how):return dict(id=int(id),corners=q.astype(float).tolist(),source=how)
class Reader:
 def __init__(self,choice='tight',multi=False):
  self.choice=choice;self.multi=multi;self.hist=deque(maxlen=3);self.remember={}
  dic=cv2.aruco.Dictionary(DICT.bytesList.copy(),6,0 if choice in ('stock','strict') else 2);d=cv2.aruco.DetectorParameters()
  self.scale=1 if choice=='stock' else 2
  if choice!='stock':
   d.adaptiveThreshWinSizeMin=3;d.adaptiveThreshWinSizeMax=35;d.adaptiveThreshWinSizeStep=4
   d.adaptiveThreshConstant=4;d.minMarkerPerimeterRate=.025;d.maxMarkerPerimeterRate=2.;d.minDistanceToBorder=2
   d.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX;d.cornerRefinementWinSize=3;d.cornerRefinementMaxIterations=15;d.cornerRefinementMinAccuracy=.03;d.errorCorrectionRate=1.
  self.det=cv2.aruco.ArucoDetector(dic,d)
 def step(self,im):
  g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) if im.ndim==3 else im
  src=g if self.scale==1 else cv2.resize(g,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
  if self.choice=='clahe':src=cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8)).apply(src)
  corners,ids,rej=self.det.detectMarkers(src)
  def q(a):return (polygon(a)+.5)/self.scale-.5
  detections={} if ids is None else {int(i):output(i,q(p),'opencv') for i,p in zip(ids.ravel(),corners)}
  old=self.remember;keep={i:(polygon(v['corners']),0) for i,v in detections.items()}
  if self.multi:
   proposals=[]
   for ri in rej:
    quad=q(ri);m=side(quad)
    if 10<=m<=120 and max(np.linalg.norm(quad-np.roll(quad,1,axis=0),axis=1))<2.1*m and cv2.contourArea(quad)>.40*m*m:
     proposals.append((quad,None,0))
   if self.hist:
    for i,(quad,age) in old.items():
     if i not in detections and age<2:
      now=flow(self.hist[0],g,quad)
      if now is not None:proposals.append((now,i,age+1))
   ranked=[]
   for quad,prior,age in proposals:
    v=unwrap(g,quad)
    if v is None:continue
    scores=[v];now=g;where=quad
    for last in self.hist:
     where=flow(now,last,where)
     if where is None:break
     older=unwrap(last,where)
     if older is None:break
     scores.append(older);now=last
    # Fresh evidence must remain compatible even if the historical mean is sharp.
    n=len(scores);rr=0 if self.choice=='strict' else 2
    match=decode(np.mean(scores,axis=0),rr)
    if match is None:continue
    ident,turn,hd=match
    if prior is not None and prior!=ident:continue
    if ((np.rot90(MEM[ident],turn)!=(v>.5)).sum()>max(rr+2,4)):continue
    ranked.append((hd,-n,ident,np.roll(quad,turn,axis=0),age))
   for hd,n,i,quad,age in sorted(ranked,key=lambda a:a[:3]):
    if i not in detections:detections[i]=output(i,quad,'bit_consensus' if not age else 'lk_revalidated');keep[i]=(quad,age)
  self.hist.appendleft(g.copy());self.remember=keep
  return list(detections.values())
