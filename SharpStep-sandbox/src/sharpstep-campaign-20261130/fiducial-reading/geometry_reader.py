"""Finite geometric alternatives; strict births, fixed LK revalidation after a witnessed initial read."""
import cv2,numpy as np
from reader import DICT,polygon,output
from matched import Revalidate
OPTIONS=['matched2','strict9','mean1_2','mean1_4','mean15_2','mean15_4','april1','april15','hybrid']
def primitives(cfg):
 if cfg in ['matched2','strict9']:return [(1.5,'mean9',4)]
 if cfg=='hybrid':return [(1.,'april',4),(1.5,'mean3',4)]
 if cfg.startswith('april'):return [(1. if cfg=='april1' else 1.5,'april',4)]
 sc,of=cfg.split('_');return [(1. if sc=='mean1' else 1.5,'mean3',int(of))]
class Geometry:
 def __init__(self,cfg):
  self.ops=[]
  for scale,kind,offset in primitives(cfg):
   d=cv2.aruco.DetectorParameters();dic=cv2.aruco.Dictionary(DICT.bytesList.copy(),6,2 if cfg=='matched2' else 0)
   d.minMarkerPerimeterRate=.025;d.maxMarkerPerimeterRate=2.;d.minDistanceToBorder=2;d.errorCorrectionRate=1.
   d.adaptiveThreshWinSizeMin=9;d.adaptiveThreshWinSizeMax=41 if kind=='mean3' else 9;d.adaptiveThreshWinSizeStep=16;d.adaptiveThreshConstant=offset
   d.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_APRILTAG if kind=='april' else cv2.aruco.CORNER_REFINE_SUBPIX
   d.cornerRefinementWinSize=3;d.cornerRefinementMaxIterations=15;d.cornerRefinementMinAccuracy=.03;d.aprilTagQuadDecimate=1.;d.aprilTagMinWhiteBlackDiff=5
   self.ops.append((scale,cv2.aruco.ArucoDetector(dic,d)))
 def step(self,im):
  g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);allr={}
  for sc,d in self.ops:
   src=g if sc==1 else cv2.resize(g,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)
   qs,ids,_=d.detectMarkers(src)
   if ids is not None:
    for ident,q in zip(ids.ravel(),qs):allr.setdefault(int(ident),output(ident,(polygon(q)+.5)/sc-.5,'geometric'))
  return list(allr.values())
class GeometricRead(Revalidate):
 def __init__(self,c):
  super().__init__();self.det=Geometry(c)
